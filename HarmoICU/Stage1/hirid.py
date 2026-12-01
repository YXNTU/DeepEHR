#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage 1 | HiRID raw-stage ICU admission data.

This processor follows the same public Stage1 API and file layout as MIMIC3/4,
EHRSHOT and eICU. It intentionally distinguishes unavailable outcomes from 0.

HiRID schema (v1.1.1):
  reference_data/general_table.csv (patientid, admissiontime, sex, age,
                                    discharge_status = ICU status)
  reference_data/hirid_variable_reference.csv (variableid + raw units)
  raw_stage/observation_tables/parquet/part-*.parquet
  raw_stage/pharma_records/parquet/part-*.parquet

HiRID patientid is a *per ICU admission* anonymized ID; it cannot link the
same actual patient across admissions. Never construct prior stays or readmission
negatives. HiRID lacks ICD diagnoses, confirmed prescription orders, approved
ICU procedure IDs, hospital outcome, and an actual discharge timestamp.

LOS_HOURS is a LOWER-BOUND proxy derived from the last RAW observation, as in
user's original HiRID pipeline, NOT documented discharge time. Mortality_48h
here reports ICU-discharge mortality, not in-hospital mortality; audit flags
this non-equivalence. Decompensation is missing because death time is unknown.

Observation input keeps real raw event times (no forced hourly aggregation),
ensuring the same timestamped-event semantics as other Stage1 databases and
avoiding incorrect aggregation across Parquet partitions. A later Stage2 may
choose per-source aggregation/downsampling if needed for training memory.

Run from project root: python run_stage1.py --db HIRID [--force]
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import mimic3 as common

DB = "HIRID"
PHENOTYPE_CONFIG = "core_disease_config_icd10.yaml"
OBSERVATION_COLUMNS = ["patientid", "datetime", "variableid", "value", "stringvalue", "status", "type"]
PHARMA_COLUMNS = ["patientid", "pharmaid", "givenat", "givendose", "doseunit", "recordstatus", "typeid", "subtypeid", "route", "infusionid"]
# HiRID provides *ICU*-discharge status (alive/dead/unknown), not hospital mortality.
MIN_AGE = 18
MAX_AGE = 150


def _str(v: Any) -> str:
    if v is None or pd.isna(v):
        return ""
    s = str(v).strip()
    return "" if s.lower() in {"", "nan", "none", "null", "<na>"} else s


def _sid(v: Any) -> str:
    s = _str(v)
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s




def _id_series(series: pd.Series) -> pd.Series:
    """Efficient, lossless string identifiers for integer HiRID raw Parquet IDs."""
    if pd.api.types.is_integer_dtype(series.dtype):
        return series.astype("str")
    return series.astype("string").fillna("").str.strip().str.replace(r"\.0$", "", regex=True)


def _int_status(v: Any) -> int | None:
    x = common.n_value(v)
    return int(x) if x is not None and int(x) == x and x >= 0 else None


def _filename(raw_dir: Path, *relative: str, required: bool = True) -> Path | None:
    for rel in relative:
        p = raw_dir / rel
        if p.is_file():
            return p
    if required:
        raise FileNotFoundError(f"HiRID required file absent: {relative} under {raw_dir}")
    return None


def _dir(raw_dir: Path, *relative: str, required: bool = True) -> Path | None:
    for rel in relative:
        p = raw_dir / rel
        if p.is_dir():
            return p
    if required:
        raise FileNotFoundError(f"HiRID required parquet directory absent: {relative} under {raw_dir}")
    return None


def _parquets(folder: Path) -> list[Path]:
    parts = sorted(folder.glob("*.parquet"))
    if not parts:
        parts = sorted(folder.rglob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No HiRID raw parquet parts in {folder}")
    return parts


def _csv_lower(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df.columns = [str(c).strip().casefold() for c in df.columns]
    return df


def _ref_key(x: Any) -> str:
    return re.sub(r"[\s_]+", "", str(x).casefold())


def _refcol(columns, choices, required=False):
    lut = {_ref_key(col): col for col in columns}
    for choice in choices:
        x = lut.get(_ref_key(choice))
        if x is not None:
            return x
    if required:
        raise ValueError(f"Cannot resolve any columns {choices} in {list(columns)}")
    return None


def observation_mapping(path: Path) -> dict[str, str]:
    df = _csv_lower(path)
    if "umls_name" not in df or "hirid_ids" not in df:
        raise ValueError(f"{path}: expected UMLS_Name and HIRID_IDs")
    result = {}
    for name, source in df[["umls_name", "hirid_ids"]].itertuples(index=False, name=None):
        for vid in str(source).split("|"):
            vid = _sid(vid)
            if not vid:
                continue
            if not re.fullmatch(r"\d+", vid):
                raise ValueError(f"Non-numeric HiRID observation ID {vid!r} for {name!r}")
            if vid in result and result[vid] != name:
                raise ValueError(f"Ambiguous HiRID observation variableid {vid}: {result[vid]} vs {name}")
            result[vid] = _str(name)
    if not result:
        raise ValueError("No HiRID observation identifiers in Mapping_observation.csv")
    return result


def medication_mapping(path: Path) -> dict[str, str]:
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        field = "HIRID_SOURCE_IDENTIFIERS"
        if not {"STANDARD_NAME", field}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected STANDARD_NAME and {field}")
        for row in reader:
            name = _str(row["STANDARD_NAME"])
            for item in json.loads(row[field] or "[]"):
                table = _str(item.get("source_table")).upper()
                id_type = _str(item.get("id_type")).upper()
                source_id = _sid(item.get("source_id"))
                if table != "PHARMA_RECORDS" or id_type != "PHARMAID" or not source_id:
                    raise ValueError(f"Non-HiRID pharma mapping entry: {item}")
                if source_id in out and out[source_id] != name:
                    raise ValueError(f"Ambiguous HiRID pharmaid {source_id}: {out[source_id]} / {name}")
                out[source_id] = name
    return out


def reference_units(path: Path) -> dict[str, str]:
    """Load units from raw variable reference, never invent missing units.

    A variableid may appear in more than one source table; prefer observations
    if the reference includes a source-table classifier. Ignore conflicting
    units instead of silently selecting an arbitrary one.
    """
    ref = _csv_lower(path)
    idcol = _refcol(ref.columns, ["ID", "variableid", "variable id"], required=True)
    unitcol = _refcol(ref.columns, ["Unit", "Unit of Measurement"], required=False)
    srccol = _refcol(ref.columns, ["Source Table", "SourceTable", "source"], required=False)
    if unitcol is None:
        return {}
    units: dict[str, set[str]] = defaultdict(set)
    for row in ref.itertuples(index=False, name=None):
        record = dict(zip(ref.columns, row))
        if srccol is not None:
            src = _str(record[srccol]).casefold()
            if src and ("pharma" in src or "drug" in src):
                continue
        vid, unit = _sid(record[idcol]), _str(record[unitcol])
        if vid and unit:
            units[vid].add(unit)
    return {vid: next(iter(us)) for vid, us in units.items() if len(us) == 1}


def _schema_cols(file: Path):
    import pyarrow.parquet as pq
    return pq.read_schema(str(file)).names


def _iter_parquet(file: Path, required: tuple[str, ...], optional: tuple[str, ...],
                  size: int, *, label: str, progress: bool):
    """Bounded-memory Parquet batch reader with row progress and column pruning."""
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(str(file))
    originals = {_ref_key(c): c for c in parquet.schema.names}
    to_read = []
    for c in required:
        raw = originals.get(_ref_key(c))
        if raw is None:
            raise ValueError(f"{file}: missing required column {c}; has {parquet.schema.names}")
        to_read.append(raw)
    for c in optional:
        raw = originals.get(_ref_key(c))
        if raw is not None and raw not in to_read:
            to_read.append(raw)
    bar = tqdm(total=parquet.metadata.num_rows, desc=label, unit="rows", unit_scale=True,
               dynamic_ncols=True, disable=not progress, leave=False)
    try:
        for batch in parquet.iter_batches(batch_size=max(1000, size), columns=to_read):
            df = batch.to_pandas()
            df.columns = [str(c).strip().casefold() for c in df.columns]
            bar.update(len(df))
            yield df
    finally:
        bar.close()


def check_dependencies(raw_dir: Path, mapping_dir: Path):
    general = _filename(raw_dir, "reference_data/general_table.csv", "general_table.csv")
    reference = _filename(raw_dir, "reference_data/hirid_variable_reference.csv",
                          "hirid_variable_reference.csv")
    obs_dir = _dir(raw_dir, "raw_stage/observation_tables/parquet",
                   "raw_stage/observation_tables_parquet",
                   "observation_tables_parquet", "raw_stage/observation_tables")
    pharma_dir = _dir(raw_dir, "raw_stage/pharma_records/parquet",
                      "raw_stage/pharma_records_parquet", "pharma_records_parquet",
                      "raw_stage/pharma_records", required=False)
    for required in ("Mapping_observation.csv", "Mapping_medication.csv", "Mapping_medication_label.csv",
                     "Mapping_procedure.csv", "unified_feature_config.py",
                     "unified_medication_config.py", PHENOTYPE_CONFIG):
        common.required_file(mapping_dir, required)
    obs_parts = _parquets(obs_dir)
    pharma_parts = _parquets(pharma_dir) if pharma_dir else []
    return general, reference, obs_parts, pharma_parts


def _sex(v):
    s = _str(v).casefold()
    return "MALE" if s in {"m", "male"} else "FEMALE" if s in {"f", "female"} else "UNKNOWN"


def _icu_death(v) -> float | None:
    s = _str(v).casefold()
    if s in {"dead", "death", "deceased", "expired"}:
        return 1.0
    if s in {"alive", "survived", "living"}:
        return 0.0
    return None


def initial_cohort(general: Path, audit: Counter, progress: bool) -> pd.DataFrame:
    raw = _csv_lower(general)
    required = {"patientid", "admissiontime", "age", "sex", "discharge_status"}
    if missing := required - set(raw.columns):
        raise ValueError(f"{general}: missing {sorted(missing)}")
    audit["raw_general_rows"] = len(raw)
    raw["patientid"] = raw.patientid.map(_sid)
    raw["admissiontime"] = pd.to_datetime(raw.admissiontime, errors="coerce")
    raw["age"] = pd.to_numeric(raw.age, errors="coerce")
    raw = raw[(raw.patientid != "") & raw.admissiontime.notna()].copy()
    if raw.patientid.duplicated().any():
        raise ValueError("HiRID general_table patientid is not unique: cannot infer separate admissions")
    # HiRID ages are already anonymized in age bins, including 90 for >89.
    raw["AGE"] = [float(a) if pd.notna(a) else math.nan for a in tqdm(
        raw.age, total=len(raw), desc="HiRID AGE screening", unit="stays",
        dynamic_ncols=True, disable=not progress)]
    out = raw[(raw.AGE >= MIN_AGE) & (raw.AGE < MAX_AGE)].copy()
    audit["excluded_age"] = len(raw) - len(out)
    out["SUBJECT_ID"] = out.patientid
    out["HADM_ID"] = out.patientid
    out["ICUSTAY_ID"] = out.patientid
    out["STAY"] = "HIRID_" + out.patientid
    out["GENDER"] = out.sex.map(_sex)
    out["RACE_ETHNICITY"] = "UNKNOWN"
    out["ADMISSION_TYPE"] = "UNKNOWN"
    out["ICU_TYPE"] = "UNKNOWN"  # ICU specialty isn't given by this table
    out["PRIOR_ICU_STAYS"] = -1  # -1 = UNOBSERVABLE; never silently use 0
    out["INTIME"] = out.admissiontime
    out["ICU_DEATH"] = out.discharge_status.map(_icu_death)
    out["IN_HOSPITAL_MORTALITY"] = np.nan  # not measured in HiRID
    audit["age_eligible_stays"] = len(out)
    print(f"    HiRID adult ICU admissions (prior to time-bound check): {len(out):,}", flush=True)
    return out


def observed_time_bounds(parts: list[Path], cohort: pd.DataFrame, *,
                         size: int, progress: bool, audit: Counter) -> dict[str, pd.Timestamp]:
    """HiRID does not include a true discharge time; scan last RAW observation."""
    valid = set(cohort.patientid)
    end: dict[str, pd.Timestamp] = {}
    matched = set()
    for file in tqdm(parts, desc="HiRID raw time-bound partitions", unit="files",
                     dynamic_ncols=True, disable=not progress):
        for chunk in _iter_parquet(file, ("patientid", "datetime"), (), size,
                                   label=f"Time bounds {file.name}", progress=progress):
            chunk["patientid"] = _id_series(chunk.patientid)
            sub = chunk[chunk.patientid.isin(valid)].copy()
            if sub.empty: continue
            sub["datetime"] = pd.to_datetime(sub.datetime, errors="coerce")
            sub = sub.dropna(subset=["datetime"])
            if sub.empty: continue
            matched.update(sub.patientid.unique())
            for sid, t in sub.groupby("patientid")["datetime"].max().items():
                t = pd.Timestamp(t)
                if sid not in end or t > end[sid]:
                    end[sid] = t
            audit["time_bound_raw_rows_scanned"] += len(chunk)
    audit["time_bound_stays_found"] = len(matched)
    return end


def make_cohort_with_bounds(cohort: pd.DataFrame, bounds: dict[str, pd.Timestamp],
                            audit: Counter) -> pd.DataFrame:
    cohort = cohort.copy()
    cohort["OUTTIME"] = cohort.patientid.map(bounds)
    cohort["OUTTIME"] = pd.to_datetime(cohort.OUTTIME, errors="coerce")
    cohort = cohort.dropna(subset=["OUTTIME"]).copy()
    cohort["LOS_HOURS"] = (cohort.OUTTIME - cohort.INTIME).dt.total_seconds() / 3600.0
    cohort = cohort[(cohort.LOS_HOURS > 0) & np.isfinite(cohort.LOS_HOURS)].copy()
    cohort = cohort.sort_values(["SUBJECT_ID", "INTIME"]).reset_index(drop=True)
    audit["eligible_icustays"] = len(cohort)
    audit["eligible_patients_anonymized"] = cohort.SUBJECT_ID.nunique()
    audit["outtime_is_proxy"] = len(cohort)
    print(f"    HiRID stays with positive last-observation LOS proxy: {len(cohort):,}", flush=True)
    return cohort


def _stage_no_pheno(cohort: pd.DataFrame, mapping_dir: Path, label_dir: Path,
                    audit: Counter, progress: bool) -> list[str]:
    import yaml
    with (mapping_dir / PHENOTYPE_CONFIG).open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    diseases = [str(k) for k, value in raw.items() if isinstance(value, dict)
                and value.get("use_in_benchmark", True) is not False]
    if not diseases:
        raise ValueError("No enabled phenotyping categories in YAML")
    file = label_dir / "phenotyping.csv"
    with file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["STAY", *diseases])
        for stay in tqdm(cohort.STAY, desc="HiRID unsupported phenotyping", unit="stays",
                         dynamic_ncols=True, disable=not progress):
            writer.writerow([stay] + [""] * len(diseases))
    audit["phenotyping_classes_unavailable"] = len(diseases)
    audit["phenotyping_labeled_stays"] = 0
    return diseases


def _stage_no_readmission(cohort: pd.DataFrame, label_dir: Path, audit: Counter,
                          progress: bool):
    cols = ["STAY", "ICUSTAY_ID", "ELIGIBLE", "NEXT_ICUSTAY_ID", "NEXT_HADM_ID",
            "SAME_HADM_NEXT_ICU", "HOURS_TO_NEXT_ICU", "READMISSION_48h",
            "READMISSION_7d", "READMISSION_14d", "READMISSION_30d"]
    with (label_dir / "icu_readmission.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f); writer.writerow(cols)
        for r in tqdm(cohort.itertuples(index=False), total=len(cohort),
                      desc="HiRID readmission unavailable", unit="stays",
                      dynamic_ncols=True, disable=not progress):
            writer.writerow([r.STAY, r.ICUSTAY_ID] + [""] * (len(cols) - 2))
    audit["readmission_labeled_stays"] = 0


def _observation_bad_status(x: Any) -> bool:
    status = _int_status(x)
    # Invalidated, only notified/not measured, or inequality (no exact value).
    return status is not None and bool(status & (2 | 32 | 64 | 128))


def _clean_hirid_observation(value: Any, stringvalue: Any, unit: str,
                             recipe: dict) -> tuple[float, str] | None:
    v = value if common.n_value(value) is not None else stringvalue
    val = common.classify_observation(v, value, unit, recipe)
    if val is not None:
        return val
    # For laboratory/score numeric string representation, do not guess units.
    # Config already handles dimensionless ordinal GCS with empty standard_unit.
    return None


def observations(parts: list[Path], cohort: pd.DataFrame, mapping: dict[str, str],
                 reference: dict[str, str], recipes: dict,
                 sink: common.ParquetSink, first_hour: dict[str, float],
                 audit: Counter, size: int, progress: bool):
    by_pid = {r.patientid: (r.STAY, r.INTIME, float(r.LOS_HOURS))
              for r in cohort.itertuples(index=False)}
    valid_pids = set(by_pid)
    allowed = set(mapping)
    matched_stays, clean_stays = set(), set()
    buf: list[dict] = []
    for file in tqdm(parts, desc="HiRID Observation partitions", unit="files",
                     dynamic_ncols=True, disable=not progress):
        for chunk in _iter_parquet(file, ("patientid", "datetime", "variableid", "value"),
                                   ("stringvalue", "status", "type"), size,
                                   label=f"Observation {file.name}", progress=progress):
            audit["observation_raw_rows_scanned"] += len(chunk)
            chunk["patientid"] = _id_series(chunk.patientid)
            sub = chunk[chunk.patientid.isin(valid_pids)].copy()
            if sub.empty:continue
            sub["variableid"] = _id_series(sub.variableid)
            sub = sub[sub.variableid.isin(allowed)].copy()
            if sub.empty:continue
            sub["datetime"] = pd.to_datetime(sub.datetime, errors="coerce")
            sub = sub.dropna(subset=["datetime"])
            if sub.empty:continue
            sub["_start"] = sub.patientid.map(lambda p: by_pid[p][1])
            sub["_los"] = sub.patientid.map(lambda p: by_pid[p][2])
            sub["_hours"] = (sub.datetime - sub._start).dt.total_seconds() / 3600.0
            sub = sub[sub._hours.between(0., sub._los, inclusive="both")].copy()
            if sub.empty:continue
            matched_stays.update(sub.patientid.unique())
            if "status" in sub:
                sub = sub[~sub.status.map(_observation_bad_status)].copy()
            if sub.empty:continue
            if "stringvalue" not in sub:
                sub["stringvalue"] = ""
            # Explicit column subset avoids pandas.itertuples renaming fields
            # whose names begin with underscores (e.g. `_hours` -> `_8`).
            clean_cols = ["patientid", "variableid", "value", "stringvalue", "_hours"]
            for pid, vid, raw_value, string_value, raw_hours in sub[clean_cols].itertuples(index=False, name=None):
                name = mapping.get(vid)
                recipe = recipes.get(name)
                if recipe is None: continue
                unit = reference.get(vid, "")
                cleaned = _clean_hirid_observation(raw_value, string_value, unit, recipe)
                if cleaned is None:
                    audit["observation_cleaning_rejected"] += 1
                    continue
                value, standard_unit = cleaned
                stay, _, _ = by_pid[pid]
                hours = float(round(raw_hours, 6))
                buf.append({"STAY": stay, "HOURS": hours,
                            "NAME": name, "FEATURE_TYPE": recipe.get("feature_type", "numeric"),
                            "VALUE": float(value), "STANDARD_UNIT": standard_unit,
                            "SOURCE_TABLE": "OBSERVATION_TABLES", "SOURCE_ID": vid})
                clean_stays.add(pid)
                first_hour[stay] = min(first_hour.get(stay, math.inf), hours)
                common._flush(sink, buf)
            audit["observation_linked_stays"] = len(matched_stays)
            audit["observation_clean_stays"] = len(clean_stays)
        print(f"    Observation partitions done: linked={len(matched_stays):,}, clean={len(clean_stays):,}; written={sink.total + len(buf):,}", flush=True)
    sink.write(buf)
    audit["observation_linked_stays"] = len(matched_stays)
    audit["observation_clean_stays"] = len(clean_stays)
    audit["observation_written"] = sink.total


def medications(parts: list[Path], cohort: pd.DataFrame, mapping: dict[str, str],
                medication_cfg, sink: common.ParquetSink, first_hour: dict[str, float],
                audit: Counter, size: int, progress: bool):
    if not parts:
        audit["medication_source_missing"] += 1
        return
    by_pid = {r.patientid: (r.STAY, r.INTIME, float(r.LOS_HOURS))
              for r in cohort.itertuples(index=False)}
    valid_pids = set(by_pid)
    valid_drugs = set(mapping)
    matched_stays, clean_stays = set(), set()
    buf = []
    for file in tqdm(parts, desc="HiRID Pharma partitions", unit="files",
                     dynamic_ncols=True, disable=not progress):
        for chunk in _iter_parquet(file, ("patientid", "pharmaid", "givenat", "givendose", "recordstatus", "typeid"),
                                   ("doseunit", "subtypeid", "route", "infusionid"), size,
                                   label=f"Pharma {file.name}", progress=progress):
            audit["medication_raw_rows_scanned"] += len(chunk)
            chunk["patientid"] = _id_series(chunk.patientid)
            sub = chunk[chunk.patientid.isin(valid_pids)].copy()
            if sub.empty:continue
            sub["pharmaid"] = _id_series(sub.pharmaid)
            sub = sub[sub.pharmaid.isin(valid_drugs)].copy()
            if sub.empty:continue
            sub["givenat"] = pd.to_datetime(sub.givenat, errors="coerce")
            sub = sub.dropna(subset=["givenat"])
            if sub.empty:continue
            sub["_start"] = sub.patientid.map(lambda p: by_pid[p][1])
            sub["_los"] = sub.patientid.map(lambda p: by_pid[p][2])
            sub["_hours"] = (sub.givenat - sub._start).dt.total_seconds() / 3600.
            sub = sub[sub._hours.between(0., sub._los, inclusive="both")].copy()
            if sub.empty:continue
            matched_stays.update(sub.patientid.unique())
            # typeid=1 denotes drugs; typeid=0 denotes non-drug fluids.
            # This column is mandatory: do not silently treat fluid as drug.
            sub = sub[sub.typeid.map(lambda v: _int_status(v) == 1)].copy()
            if sub.empty:continue
            for row in sub.to_dict("records"):
                out = medication_cfg.classify_medication_event("HIRID", "PHARMA_RECORDS", row)
                if not isinstance(out, dict) or out.get("action") == "DROP":
                    audit["medication_config_rejected"] += 1
                    continue
                mapped_name = mapping.get(row["pharmaid"])
                if out.get("standard_name") != mapped_name:
                    raise ValueError(f"Mapping_medication / unified_medication_config mismatch: {row['pharmaid']}")
                action = out["action"]
                if action not in {"KEEP_VALUE", "KEEP_NAME_ONLY"}:
                    raise ValueError(f"Unrecognized medication config action: {action}")
                stay,_,_ = by_pid[row["patientid"]]
                hours = round(float(row["_hours"]),6)
                buf.append({"STAY": stay, "HOURS": hours, "NAME": mapped_name,
                            "ACTION": action, "VALUE": out.get("value"),
                            "UNIT": out.get("unit"), "QUANTITY_TYPE": out.get("quantity_type"),
                            "SOURCE_TABLE": "PHARMA_RECORDS", "SOURCE_ID": row["pharmaid"],
                            "EVIDENCE": out.get("reason")})
                clean_stays.add(row["patientid"])
                first_hour[stay] = min(first_hour.get(stay, math.inf), hours)
                common._flush(sink, buf)
            audit["medication_linked_stays"] = len(matched_stays)
            audit["medication_clean_stays"] = len(clean_stays)
        print(f"    Pharma partitions done: linked={len(matched_stays):,}, clean={len(clean_stays):,}; written={sink.total + len(buf):,}",flush=True)
    sink.write(buf)
    audit["medication_written"] = sink.total
    audit["medication_linked_stays"] = len(matched_stays)
    audit["medication_clean_stays"] = len(clean_stays)


def empty_prescriptions(cohort: pd.DataFrame, mapping_dir: Path, labels: Path,
                        audit: Counter, progress: bool):
    # No HiRID prescribing table / no approved HiRID source IDs in Rx mapping.
    df = _csv_lower(mapping_dir / "Mapping_medication_label.csv")
    if "standard_name" not in df:
        raise ValueError("Mapping_medication_label.csv lacks STANDARD_NAME")
    names = sorted({_str(s) for s in df.standard_name if _str(s)})
    with (labels / "medication_prescription_binary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        wr = csv.writer(f);wr.writerow(["STAY", *names])
        for stay in tqdm(cohort.STAY, desc="HiRID prescriptions unavailable",unit="stays",
                         dynamic_ncols=True, disable=not progress):
            wr.writerow([stay]+[""]*len(names))
    audit["prescription_label_classes_unavailable"] = len(names)
    audit["prescription_labeled_stays"] = 0
    return len(names)


def temporal_labels(cohort: pd.DataFrame, first_hour: dict[str, float], labels: Path,
                    los_sink: common.ParquetSink, dec_sink: common.ParquetSink,
                    audit: Counter, sample_rate: float, progress: bool):
    mortal = []
    los_buf, decomp_buf = [], []
    labeled_los_stays = 0
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),desc="HiRID mortality/LOS stays",
                  unit="stays",dynamic_ncols=True,disable=not progress):
        first = first_hour.get(r.STAY, math.inf)
        if r.LOS_HOURS >= 48.0 and first <= 48.0:
            # ICU mortality here! Never present as hospital mortality.
            mortal.append({"STAY": r.STAY, "PERIOD_LENGTH_HOURS": 48.0,
                           "Y_TRUE": float(r.ICU_DEATH) if pd.notna(r.ICU_DEATH) else None})
        if not math.isfinite(first):
            audit["stays_without_clean_events"] += 1
            continue
        labeled_los_stays += 1
        for t in np.arange(0., float(r.LOS_HOURS), sample_rate):
            if t <= common.MIN_PREDICTION_HOURS or t <= first:
                continue
            t = float(round(t, 4))
            los_buf.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":t,
                            "Y_TRUE":float(round(float(r.LOS_HOURS)-t,4))})
            decomp_buf.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":t,"Y_TRUE":None})
            common._flush(los_sink,los_buf)
            common._flush(dec_sink,decomp_buf)
    los_sink.write(los_buf)
    dec_sink.write(decomp_buf)
    pd.DataFrame(mortal,columns=["STAY","PERIOD_LENGTH_HOURS","Y_TRUE"]).to_csv(
        labels/"mortality_48h.csv",index=False)
    audit["mortality_48h_samples"] = len(mortal)
    audit["mortality_48h_labeled"] = sum(x["Y_TRUE"] is not None for x in mortal)
    audit["mortality_48h_ICU_outcome_NOT_hospital"] = 1
    audit["los_proxy_labeled_stays"] = labeled_los_stays
    audit["los_proxy_temporal_samples"] = los_sink.total
    audit["decomp_temporal_samples_missing"] = dec_sink.total


def static_and_metadata(cohort: pd.DataFrame, inp: Path, aud: Path):
    cohort[["STAY","AGE","GENDER","RACE_ETHNICITY","ADMISSION_TYPE",
            "ICU_TYPE","PRIOR_ICU_STAYS"]].to_csv(inp/"static.csv",index=False)
    cohort[["STAY","SUBJECT_ID","HADM_ID","ICUSTAY_ID","INTIME","OUTTIME",
            "LOS_HOURS","ICU_DEATH","IN_HOSPITAL_MORTALITY","discharge_status"]].to_csv(
                aud/"cohort_metadata_NOT_INPUT.csv",index=False)


def run(*, raw_dir: Path, mapping_dir: Path, output_dir: Path,
        seed: int = 42, train_ratio: float = .8, split_unit: str = "stay",
        chunk_size: int = 300_000, sample_rate: float = 1., force: bool = False,
        progress: bool = True):
    raw_dir, mapping_dir, output_dir = map(Path, (raw_dir,mapping_dir,output_dir))
    general, ref, obs_parts, pharma_parts = check_dependencies(raw_dir,mapping_dir)
    obs_cfg = common.load_module(mapping_dir/"unified_feature_config.py", "harmoicu_hirid_feature_config")
    med_cfg = common.load_module(mapping_dir/"unified_medication_config.py", "harmoicu_hirid_medication_config")
    recipes = getattr(obs_cfg,"FEATURE_RECIPES",None)
    if not isinstance(recipes,dict):
        raise ValueError("Final unified_feature_config.py must export FEATURE_RECIPES dict")
    obs_map = observation_mapping(mapping_dir/"Mapping_observation.csv")
    med_map = medication_mapping(mapping_dir/"Mapping_medication.csv")
    unmapped = sorted(set(obs_map.values())-set(recipes))
    if unmapped:
        raise ValueError(f"HiRID mapped observation features missing from unified FEATURE_RECIPES: {unmapped}")
    cfg_index = getattr(med_cfg,"SOURCE_MAPPING",{})
    for pid, name in med_map.items():
        if ("HIRID","PHARMA_RECORDS","PHARMAID",pid) not in cfg_index:
            raise ValueError(f"HiRID medication mapping id not in unified config: {pid}")
    units = reference_units(ref)
    if output_dir.exists() and not force:
        raise RuntimeError(f"Output exists: {output_dir}; rerun with --force to replace it")
    tmp = output_dir.with_name(output_dir.name+"__INCOMPLETE")
    if tmp.exists():
        if not force:
            raise RuntimeError(f"Incomplete prior HiRID output exists: {tmp}; rerun with --force")
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    inp, lab, split, aud = (tmp/folder for folder in ("Input","Label","Split","Audit"))
    for folder in (inp,lab,split,aud):folder.mkdir()
    sinks = {
        "observation":common.ParquetSink(inp/"observations.parquet",common.INPUT_OBS_SCHEMA),
        "medication":common.ParquetSink(inp/"medications.parquet",common.INPUT_MED_SCHEMA),
        "procedure_event":common.ParquetSink(inp/"procedure_events.parquet",common.INPUT_PROC_SCHEMA),
        "procedure_continuous":common.ParquetSink(inp/"procedure_continuous.parquet",common.INPUT_PROC_SCHEMA),
        "prescription_source":common.ParquetSink(lab/"prescription_events.parquet",common.RX_SCHEMA),
        "los":common.ParquetSink(lab/"los_hourly.parquet",common.TEMPORAL_LABEL_SCHEMA),
        "decomp":common.ParquetSink(lab/"decompensation_hourly.parquet",common.TEMPORAL_LABEL_SCHEMA),
    }
    audit=Counter()
    try:
        print("\n[Stage 1/8] HiRID adult ICU cohort & static features",flush=True)
        initial=initial_cohort(general,audit,progress)
        if initial.empty:
            raise RuntimeError("No adult HiRID entries in general_table.csv")
        print("    Computing last raw observed time (NOT actual ICU discharge)",flush=True)
        bounds=observed_time_bounds(obs_parts,initial,size=chunk_size,progress=progress,audit=audit)
        cohort=make_cohort_with_bounds(initial,bounds,audit)
        if cohort.empty:
            raise RuntimeError("No HiRID stays have a positive observed LOS proxy")
        partition=common.make_split(cohort,seed=seed,ratio=train_ratio,unit=split_unit)
        partition.to_csv(split/"train_test.csv",index=False)
        for p in ("train","test"):
            partition[partition.PARTITION==p].to_csv(split/f"{p}_stays.csv",index=False)
        audit["train_stays"]=int(partition.PARTITION.eq("train").sum())
        audit["test_stays"]=int(partition.PARTITION.eq("test").sum())
        static_and_metadata(cohort,inp,aud)
        print("\n[Stage 2/8] Disease phenotyping: unsupported (NA labels)",flush=True)
        diseases=_stage_no_pheno(cohort,mapping_dir,lab,audit,progress)
        print("\n[Stage 3/8] Readmission: unsupported (anonymous per-admission IDs)",flush=True)
        _stage_no_readmission(cohort,lab,audit,progress)
        first_hour={}
        print("\n[Stage 4/8] Observation: source variableid + unified FEATURE_RECIPES",flush=True)
        observations(obs_parts,cohort,obs_map,units,recipes,sinks["observation"],first_hour,
                     audit,chunk_size,progress)
        print("\n[Stage 5/8] Actual administered medications: pharma_records",flush=True)
        medications(pharma_parts,cohort,med_map,med_cfg,sinks["medication"],first_hour,
                    audit,chunk_size,progress)
        print("\n[Stage 6/8] Procedures: no approved HiRID procedure mapping",flush=True)
        audit["procedure_approved_ids"]=0
        print("\n[Stage 7/8] Prescription order labels: source unavailable (NA)",flush=True)
        n_rx=empty_prescriptions(cohort,mapping_dir,lab,audit,progress)
        print("\n[Stage 8/8] ICU mortality 48h / proxy LOS / unavailable decomp",flush=True)
        temporal_labels(cohort,first_hour,lab,sinks["los"],sinks["decomp"],audit,
                        sample_rate,progress)
        for sink in sinks.values():sink.close()
        common.write_procedure_duration_summary(inp/"procedure_continuous.parquet",
                                                inp/"procedure_continuous_duration_by_stay.csv")
        summary={
            "database":DB,"raw_dir":str(raw_dir),"mapping_dir":str(mapping_dir),
            "cohort":"18<=AGE<150; one anonymous patientid = one unique ICU admission; valid positive observed time range",
            "static_six_fields":"AGE, GENDER known; RACE_ETHNICITY, ADMISSION_TYPE, ICU_TYPE unknown; PRIOR_ICU_STAYS=-1 (unknown)",
            "subject_identifier":"HiRID patientid is not linkable across different ICU admissions; SUBJECT_ID/HADM_ID/ICUSTAY_ID identical only as technical identifiers",
            "observation_time":"real timestamp translated to hours since general_table.admissiontime; raw measurements preserved; not hourly downsampled",
            "observation_mapped_concepts":len(set(obs_map.values())),
            "observation_mapped_raw_ids":len(obs_map),
            "medication_mapped_concepts":len(set(med_map.values())),
            "medication_mapped_pharmaids":len(med_map),
            "medication_input":"PHARMA_RECORDS recordstatus bit 8 valid recorded dose and not invalidated/notified; mandatory positive givendose; actual delivery not Rx orders",
            "procedure":"no authorized HIRID procedure mapping; event/continuous Parquet files empty; absence of mapping is not negative procedure label",
            "prescription":"no HiRID physician order source; all Rx labels NA, not 0; approved HiRID Rx IDs=0",
            "phenotyping":"no diagnosis/ICD source; all configured phenotype columns NA, not negative",
            "phenotyping_configured_classes":len(diseases),"prescription_configured_classes":n_rx,
            "readmission":"cannot link actual patient across anonymous ICU admissions; all windows NA",
            "mortality_48h":"ICU discharge mortality (discharge_status alive/dead/unknown), NOT in-hospital mortality; only stays with 48h data; non-equivalent outcome to MIMIC and requires separate evaluation flag",
            "in_hospital_mortality":"unavailable (NA), never derived from ICU death status",
            "death_timestamp":"unknown; decompensation hourly labels NA",
            "los":"last RAW recorded observation minus ICU admission time = lower-bound LOS PROXY; no actual ICU discharge timestamp in source; do not treat as ground-truth LOS",
            "sample_rate_hours":sample_rate,"seed":seed,"train_ratio":train_ratio,
            "split_unit":split_unit,"chunk_size":chunk_size,
            "parquet_rows":{name:s.total for name,s in sinks.items()},
            "counts":dict(sorted(audit.items())),
        }
        (aud/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        with (aud/"counts.csv").open("w",encoding="utf-8-sig",newline="") as file:
            writer=csv.writer(file);writer.writerow(["METRIC","COUNT"]);writer.writerows(sorted(audit.items()))
        (aud/"README.txt").write_text(
            "HiRID Stage1: input observations are real timestamped raw rows cleaned with unified recipe.\n"
            "AGE is binned per HiRID deidentification. Only AGE/GENDER among six Static are observable.\n"
            "OUTTIME/LOS_HOURS are last observation proxy, NOT ICU discharge.\n"
            "Discharge status is ICU mortality, NOT hospital mortality.\n"
            "No true death timestamp, no ICD disease labels, no prescription-order records, no linkable ICU readmissions.\n"
            "Unsupported labels are NA, never zero.\n"
            "Original data read-only. Inspect summary.json limitations before comparison with MIMIC.\n",
            encoding="utf-8")
        if output_dir.exists():shutil.rmtree(output_dir)
        tmp.rename(output_dir)
        print(f"\n[DONE] HiRID Stage1: {len(cohort):,} ICU admissions | obs={sinks['observation'].total:,} | administered={sinks['medication'].total:,} | proxy LOS labels={sinks['los'].total:,}\n[DONE] {output_dir}",flush=True)
    except Exception:
        for sink in sinks.values():
            try:sink.close()
            except Exception:pass
        print(f"[FAILED] Partial output at {tmp}; rerun with --force to clear",flush=True)
        raise


if __name__=="__main__":
    raise SystemExit("Run: python run_stage1.py --db HIRID")
