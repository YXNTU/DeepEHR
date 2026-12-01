#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage 1 | MIMIC-III complete single-database preprocessing.

Based on the four original MIMIC3 scripts, with the revised Mapping formats,
medication administration and prescription labels, strict procedures,
independent ICU stay samples and reproducible random 80/20 split.

NO Stage2 logic. NO external/testset.csv split. Original MIMIC-III is read-only.

Required mapping/ files:
    Mapping_observation.csv
    Mapping_medication.csv
    Mapping_medication_label.csv
    Mapping_procedure.csv
    unified_feature_config.py  (final generated FEATURE_RECIPES; observation_config.py is builder)
    unified_medication_config.py
    procedure_config.py
    core_disease_config_icd10.yaml

Requires: pandas numpy pyarrow pyyaml (Python 3.10+)

Input and labels are saved separately to Stage1data/MIMIC3/{Input,Label,Split,Audit}.
Rows are keyed by STAY = MIMIC3_<ICUSTAY_ID>. Every different ICUSTAY_ID
is a separate sample, including repeated ICU stays in one HADM_ID.
"""
from __future__ import annotations

import bisect
import csv
import gzip
import importlib.util
import sys
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tqdm.auto import tqdm

WINDOW_HOURS = (48, 7 * 24, 14 * 24, 30 * 24)
MIN_AGE, MAX_AGE = 18, 150  # preserve previous MIMIC3 selection; no age correction
MIN_PREDICTION_HOURS = 4.0
DECOMP_HORIZON_HOURS = 24.0


class ParquetSink:
    """Stream rows with an explicit stable schema, including empty datasets."""
    def __init__(self, path: Path, columns: dict[str, pa.DataType]):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.schema = pa.schema([(name, dtype) for name, dtype in columns.items()])
        self.writer = None
        self.total = 0

    def write(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        df = pd.DataFrame.from_records(rows, columns=self.schema.names)
        table = pa.Table.from_pandas(df, schema=self.schema, preserve_index=False, safe=False)
        if self.writer is None:
            self.writer = pq.ParquetWriter(str(self.path), self.schema, compression="zstd")
        self.writer.write_table(table)
        self.total += len(df)

    def close(self) -> None:
        if self.writer is None:
            self.writer = pq.ParquetWriter(str(self.path), self.schema, compression="zstd")
        self.writer.close()
        self.writer = None


STR = pa.string()
F64 = pa.float64()
INPUT_OBS_SCHEMA = {
    "STAY": STR, "HOURS": F64, "NAME": STR,
    "FEATURE_TYPE": STR, "VALUE": F64, "STANDARD_UNIT": STR,
    "SOURCE_TABLE": STR, "SOURCE_ID": STR,
}
INPUT_MED_SCHEMA = {
    "STAY": STR, "HOURS": F64, "NAME": STR, "ACTION": STR,
    "VALUE": F64, "UNIT": STR, "QUANTITY_TYPE": STR,
    "SOURCE_TABLE": STR, "SOURCE_ID": STR, "EVIDENCE": STR,
}
INPUT_PROC_SCHEMA = {
    "STAY": STR, "HOURS": F64, "NAME": STR, "PROCEDURE_TYPE": STR,
    "END_HOURS": F64, "DURATION_HOURS": F64, "SOURCE_ID": STR,
}
RX_SCHEMA = {
    "STAY": STR, "NAME": STR, "NDC": STR, "PRESCRIPTION_START_DATE": STR,
    "TIME_PRECISION": STR,
}
TEMPORAL_LABEL_SCHEMA = {
    "STAY": STR, "PERIOD_LENGTH_HOURS": F64, "Y_TRUE": F64,
}


def load_module(module_path: Path, tag: str):
    if not module_path.is_file():
        raise FileNotFoundError(str(module_path))
    spec = importlib.util.spec_from_file_location(tag, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_path}")
    mod = importlib.util.module_from_spec(spec)
    # Dataclasses, enum/type introspection and postponed annotations require
    # the executing module to be visible in sys.modules.
    existing = sys.modules.get(tag)
    sys.modules[tag] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        if existing is None:
            sys.modules.pop(tag, None)
        else:
            sys.modules[tag] = existing
        raise
    return mod


def find_raw(raw_dir: Path, name: str) -> Path:
    """Find a MIMIC-III table (supports csv, csv.gz and nested v1.4 folders)."""
    candidates = (name.lower(), name.lower() + ".gz")
    for folder in (raw_dir, raw_dir / "1.4", raw_dir / "mimiciii", raw_dir / "mimiciii" / "1.4"):
        if not folder.is_dir():
            continue
        by_name = {p.name.lower(): p for p in folder.iterdir() if p.is_file()}
        for candidate in candidates:
            if candidate in by_name:
                return by_name[candidate]
    raise FileNotFoundError(f"MIMIC-III source table {name} not found under {raw_dir}")


def required_file(mapping_dir: Path, name: str) -> Path:
    path = mapping_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing mapping/config: {path}")
    return path


def dt(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def norm_id(value: Any) -> str:
    s = str(value).strip()
    if s.lower() in {"nan", "none", "", "<na>"}:
        return ""
    if re.fullmatch(r"\d+\.0", s):
        return s[:-2]
    return s


def norm_ndc(value: Any) -> str:
    """Preserve leading zeros and separators; do not convert NDC to integer."""
    return "" if pd.isna(value) else str(value).strip()


def n_value(value: Any):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def age_at_icu(intime: pd.Timestamp, dob: pd.Timestamp) -> float:
    """Age without pandas Timedelta overflow for deidentified MIMIC-III DOBs.

    pandas Timedelta has a ~292-year maximum; the intentionally shifted DOBs
    can span >300 years even though the final cohort policy is AGE < 150.
    Python datetime subtraction supports these spans, letting us filter normally.
    """
    if pd.isna(intime) or pd.isna(dob):
        return math.nan
    # No pandas.Timestamp subtraction here: it may raise OutOfBoundsTimedelta.
    a = intime.to_pydatetime() if isinstance(intime, pd.Timestamp) else intime
    b = dob.to_pydatetime() if isinstance(dob, pd.Timestamp) else dob
    return (a - b).total_seconds() / (365.2425 * 86400)


def standard_race(s: Any) -> str:
    s = str(s).strip().upper()
    if s in {"", "NAN", "UNKNOWN/NOT SPECIFIED", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER", "OTHER/UNKNOWN"}:
        return "UNKNOWN"
    if "HISPANIC" in s or "LATINO" in s:
        return "HISPANIC_LATINO"
    if "WHITE" in s or "CAUCASIAN" in s:
        return "WHITE"
    if "BLACK" in s or "AFRICAN" in s:
        return "BLACK"
    if "ASIAN" in s:
        return "ASIAN"
    return "OTHER"


def observation_map(path: Path) -> dict[str, str]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"UMLS_Name", "MIMIC3_IDs"}.issubset(df.columns):
        raise ValueError("Mapping_observation.csv needs UMLS_Name, MIMIC3_IDs")
    mapping = {}
    for row in df.itertuples(index=False):
        name = row.UMLS_Name.strip()
        for sid in re.findall(r"\d+", row.MIMIC3_IDs):
            if sid in mapping and mapping[sid] != name:
                raise ValueError(f"Observation ITEMID {sid} maps to both {mapping[sid]} and {name}")
            mapping[sid] = name
    return mapping


def json_mapping(path: Path, table_whitelist: set[str]) -> dict[tuple[str, str, str], str]:
    """Read actual wide Mapping format; preserve NDCs with leading zeros."""
    result: dict[tuple[str, str, str], str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"STANDARD_NAME", "MIMIC3_SOURCE_IDENTIFIERS"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected wide Mapping columns: {path.name}")
        for row in reader:
            name = row["STANDARD_NAME"].strip()
            for x in json.loads(row.get("MIMIC3_SOURCE_IDENTIFIERS") or "[]"):
                table = str(x.get("source_table") or "").upper()
                id_type = str(x.get("id_type") or "").upper()
                sid = str(x.get("source_id") or "").strip()
                if table not in table_whitelist:
                    raise ValueError(f"{path.name}: unexpected source table {table}")
                if not name or not sid or not id_type:
                    raise ValueError(f"{path.name}: incomplete MIMIC3 mapping entry")
                key = (table, id_type, sid)
                if key in result and result[key] != name:
                    raise ValueError(f"Ambiguous mapping {key}: {result[key]} / {name}")
                result[key] = name
    return result


def classify_observation(value_raw: Any, valuenum: Any, unit: Any, recipe: dict) -> tuple[float, str] | None:
    """Apply the FINAL unified FEATURE_RECIPES, including units before binning.

    Never treat a missing/unknown unit as evidence of a different unit. For a
    dimensionless standard unit, only an empty unit or explicitly mapped alias
    is permitted. Numeric-binned Troponin values MUST be unit-normalized before
    comparing to the clinical bins; otherwise 5 ng/L could be misclassified.
    """
    typ = recipe.get("feature_type")
    rules = recipe.get("discard_rules") or {}
    raw_text = str(value_raw).strip() if not pd.isna(value_raw) else ""
    if raw_text.casefold() in {str(t).strip().casefold() for t in rules.get("invalid_texts", [])}:
        return None
    codes = recipe.get("categorical_mapping") or {}
    standard_unit = str(recipe.get("standard_unit") or "").strip()
    if typ in {"categorical", "numeric_binned"}:
        for alias, code in codes.items():
            if str(alias).strip().casefold() == raw_text.casefold():
                x = n_value(code)
                return (x, "") if x is not None else None
        if typ == "categorical":
            return None
    if typ not in {"numeric", "numeric_binned"}:
        return None

    raw_numeric = n_value(valuenum)
    if raw_numeric is None:
        raw_numeric = n_value(value_raw)
    if raw_numeric is None:
        return None

    u = "" if pd.isna(unit) else str(unit).strip()
    conversions = recipe.get("unit_conversions") or {}
    factor = 1.0 if u.casefold() == standard_unit.casefold() else None
    if factor is None:
        for alias, converter in conversions.items():
            if u.casefold() == str(alias).strip().casefold():
                factor = converter
                break
    if factor is None:
        return None
    try:
        x = factor(raw_numeric) if callable(factor) else raw_numeric * float(factor)
    except (ValueError, TypeError, OverflowError, ZeroDivisionError):
        return None
    if not math.isfinite(x):
        return None
    if rules.get("min_valid") is not None and x < rules["min_valid"]:
        return None
    if rules.get("max_valid") is not None and x > rules["max_valid"]:
        return None
    if typ == "numeric_binned":
        return float(bisect.bisect_right(recipe.get("numeric_bins") or [], x)), ""
    return float(x), standard_unit


def attach_stays(df: pd.DataFrame, cohort: pd.DataFrame, time_col: str, *, stay_col: str = "ICUSTAY_ID") -> pd.DataFrame:
    """Strict HADM + ICU time interval alignment, multiple ICU stays supported.

    When the raw row has an ICU ID it must agree. Rows with missing ICU ID
    must have EXACTLY ONE matching stay (avoid cross-stay duplication).
    """
    if df.empty:
        return df
    work = df.copy()
    work["_source_row"] = np.arange(len(work), dtype=np.int64)
    work[time_col] = dt(work[time_col])
    work = work[work[time_col].notna() & work["HADM_ID"].notna() & work["SUBJECT_ID"].notna()]
    if work.empty:
        return work
    work["HADM_ID"] = pd.to_numeric(work["HADM_ID"], errors="coerce")
    work["SUBJECT_ID"] = pd.to_numeric(work["SUBJECT_ID"], errors="coerce")
    if stay_col not in work.columns:
        work[stay_col] = np.nan
    work[stay_col] = pd.to_numeric(work[stay_col], errors="coerce")
    st = cohort[["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME", "STAY"]].copy()
    joined = work.merge(st, on=["SUBJECT_ID", "HADM_ID"], how="inner", suffixes=("", "_linked"))
    if joined.empty:
        return joined
    valid = joined[time_col].between(joined["INTIME"], joined["OUTTIME"], inclusive="both")
    valid &= joined[stay_col].isna() | (joined[stay_col] == joined["ICUSTAY_ID_linked"])
    joined = joined.loc[valid].copy()
    if joined.empty:
        return joined
    counts = joined.groupby("_source_row")["ICUSTAY_ID_linked"].transform("nunique")
    joined = joined[counts == 1].copy()
    joined["HOURS"] = ((joined[time_col] - joined["INTIME"]).dt.total_seconds() / 3600).round(4)
    return joined


def _chunk_read(path: Path, *, size: int, dtype: dict | None = None,
                usecols: list[str] | None = None,
                progress_label: str | None = None, progress: bool = True,
                sample_metrics: dict[str, int] | None = None):
    """Chunk-stream CSV/CSV.GZ with a REAL byte-based progress bar + ETA.

    The denominator is on-disk (compressed) bytes. For gz files, the progress
    tracks the underlying compressed stream, not decompressed bytes. Pandas
    may read ahead internally, so percentages can jump slightly between chunks.
    The live postfix separately shows source rows read AND distinct ICU stay
    samples matched/kept (denominator is the eligible cohort, not raw row count).
    """
    path = Path(path)
    total = path.stat().st_size
    label = progress_label or path.name
    raw_count = 0
    last_pos = 0
    with path.open("rb") as raw_file:
        reader_file = gzip.GzipFile(fileobj=raw_file, mode="rb") if path.suffix.lower() == ".gz" else raw_file
        try:
            with tqdm(total=total, desc=label, unit="B", unit_scale=True,
                      dynamic_ncols=True, mininterval=0.5, position=0,
                      leave=True, disable=not progress) as bar:
                iterator = pd.read_csv(reader_file, chunksize=size, low_memory=False,
                                       dtype=dtype, usecols=usecols, compression=None)
                for chunk in iterator:
                    raw_count += len(chunk)
                    position = min(total, raw_file.tell())
                    bar.update(max(0, position - last_pos))
                    last_pos = position
                    yield chunk
                    if progress:
                        parts = [f"raw_rows={raw_count:,}"]
                        if sample_metrics is not None:
                            sample_total = int(sample_metrics.get("total_samples", 0))
                            linked = int(sample_metrics.get("linked_samples", 0))
                            cleaned = int(sample_metrics.get("clean_samples", 0))
                            parts.append(f"matched={linked:,}/{sample_total:,}")
                            parts.append(f"clean={cleaned:,}/{sample_total:,}")
                        bar.set_postfix_str(", ".join(parts), refresh=False)
                bar.update(max(0, total - last_pos))
        finally:
            if reader_file is not raw_file:
                reader_file.close()


def _rowdict(row) -> dict:
    return row._asdict()


def _flush(sink: ParquetSink, buffer: list[dict], *, threshold: int = 50_000):
    if len(buffer) >= threshold:
        sink.write(buffer)
        buffer.clear()


def _iso(t: Any) -> str:
    return pd.Timestamp(t).isoformat() if pd.notna(t) else ""


def _progress(name: str, n: int):
    print(f"    [scan complete] {name}: {n:,} source rows", flush=True)


def create_cohort(raw_dir: Path, audit: Counter, *, progress: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[Cohort] Read PATIENTS, ADMISSIONS, ICUSTAYS and build static inputs", flush=True)
    patients = pd.read_csv(find_raw(raw_dir, "PATIENTS.csv"), usecols=["SUBJECT_ID", "GENDER", "DOB"])
    admissions = pd.read_csv(find_raw(raw_dir, "ADMISSIONS.csv"), usecols=[
        "SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME", "DEATHTIME",
        "HOSPITAL_EXPIRE_FLAG", "ADMISSION_TYPE", "ETHNICITY",
    ])
    icu = pd.read_csv(find_raw(raw_dir, "ICUSTAYS.csv"), usecols=[
        "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME", "FIRST_CAREUNIT", "LAST_CAREUNIT",
    ])
    print(f"    Raw ICU stay rows: {len(icu):,}; patients: {len(patients):,}; admissions: {len(admissions):,}", flush=True)
    for col in ("DOB",):
        patients[col] = dt(patients[col])
    for col in ("ADMITTIME", "DISCHTIME", "DEATHTIME"):
        admissions[col] = dt(admissions[col])
    for col in ("INTIME", "OUTTIME"):
        icu[col] = dt(icu[col])
    icu = icu.dropna(subset=["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME"])
    icu = icu[icu["OUTTIME"] > icu["INTIME"]].copy()
    icu = icu.drop_duplicates(subset=["ICUSTAY_ID"], keep="first")
    icu = icu.sort_values(["SUBJECT_ID", "INTIME", "ICUSTAY_ID"]).reset_index(drop=True)
    audit["raw_valid_icustays"] = len(icu)

    # Full history for prior stay counts / readmission outcomes, regardless of
    # whether the earlier/later stay passes the selected training cohort filter.
    icu["PRIOR_ICU_STAYS"] = 0
    for _, indices in icu.groupby("SUBJECT_ID", sort=False).groups.items():
        ins = icu.loc[indices, "INTIME"].tolist()
        icu.loc[indices, "PRIOR_ICU_STAYS"] = [bisect.bisect_left(ins, t) for t in ins]

    cohort = icu.merge(admissions, on=["SUBJECT_ID", "HADM_ID"], how="inner", validate="many_to_one")
    cohort = cohort.merge(patients, on="SUBJECT_ID", how="inner", validate="many_to_one")
    # This is actual sample-level progress (one ICU stay per unit), not "0/8 steps".
    age_pairs = zip(cohort["INTIME"], cohort["DOB"])
    cohort["AGE"] = [age_at_icu(t, d) for t, d in tqdm(
        age_pairs, total=len(cohort), desc="Cohort AGE screening", unit="stays",
        dynamic_ncols=True, position=0, leave=True, disable=not progress)]
    age_mask = (cohort["AGE"] >= MIN_AGE) & (cohort["AGE"] < MAX_AGE)
    audit["excluded_age_or_invalid_dob"] = int((~age_mask).sum())
    cohort = cohort.loc[age_mask].copy()
    cohort["STAY"] = "MIMIC3_" + cohort["ICUSTAY_ID"].astype("int64").astype(str)
    cohort["GENDER"] = cohort["GENDER"].map({"M": "MALE", "F": "FEMALE"}).fillna("UNKNOWN")
    cohort["RACE_ETHNICITY"] = cohort["ETHNICITY"].map(standard_race)
    cohort["ADMISSION_TYPE"] = cohort["ADMISSION_TYPE"].fillna("UNKNOWN").astype(str).str.upper()
    cohort["ICU_TYPE"] = cohort["FIRST_CAREUNIT"].fillna("UNKNOWN").astype(str).str.upper()
    cohort["IN_HOSPITAL_MORTALITY"] = (cohort["HOSPITAL_EXPIRE_FLAG"].fillna(0) == 1).astype(int)
    cohort["IN_ICU_MORTALITY"] = (
        (cohort["DEATHTIME"] >= cohort["INTIME"]) &
        (cohort["DEATHTIME"] <= cohort["OUTTIME"])
    ).astype(int)
    cohort["LOS_HOURS"] = (cohort["OUTTIME"] - cohort["INTIME"]).dt.total_seconds() / 3600
    cohort = cohort.sort_values(["SUBJECT_ID", "INTIME", "ICUSTAY_ID"]).reset_index(drop=True)
    audit["eligible_icustays"] = len(cohort)
    audit["eligible_patients"] = cohort["SUBJECT_ID"].nunique()
    print(f"    Eligible ICU stay samples: {len(cohort):,}; unique patients: {audit['eligible_patients']:,}; excluded age/DOB: {audit['excluded_age_or_invalid_dob']:,}", flush=True)
    return cohort, icu


def make_split(cohort: pd.DataFrame, *, seed: int, ratio: float, unit: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if unit == "patient":
        ids = np.array(sorted(cohort["SUBJECT_ID"].unique()))
        shuffled = rng.permutation(ids)
        train_ids = set(shuffled[:int(round(len(shuffled) * ratio))])
        parts = np.where(cohort["SUBJECT_ID"].isin(train_ids), "train", "test")
    else:
        ids = np.array(cohort["STAY"].tolist())
        shuffled = rng.permutation(ids)
        train_ids = set(shuffled[:int(round(len(shuffled) * ratio))])
        parts = np.where(cohort["STAY"].isin(train_ids), "train", "test")
    return pd.DataFrame({"STAY": cohort["STAY"], "SUBJECT_ID": cohort["SUBJECT_ID"], "PARTITION": parts})


def save_pheno_labels(raw_dir: Path, mapping_dir: Path, cohort: pd.DataFrame, label_dir: Path,
                      progress: bool = True) -> list[str]:
    yaml_path = required_file(mapping_dir, "core_disease_config_icd10.yaml")
    with yaml_path.open(encoding="utf-8") as f:
        diseases = yaml.safe_load(f)
    if not isinstance(diseases, dict):
        raise ValueError("Disease YAML should be dict[disease] -> config")
    names: list[str] = []
    lookup: dict[str, set[str]] = defaultdict(set)
    for name, cfg in diseases.items():
        if not isinstance(cfg, dict) or cfg.get("use_in_benchmark", True) is False:
            continue
        codes = cfg.get("codes") or []  # MIMIC3 ICD-9; not icd10_codes
        if not codes:
            continue
        names.append(str(name))
        for code in codes:
            lookup[str(code).strip()].add(str(name))
    dx = pd.read_csv(find_raw(raw_dir, "DIAGNOSES_ICD.csv"), usecols=["HADM_ID", "ICD9_CODE"], dtype={"ICD9_CODE": str})
    dx = dx.dropna(subset=["HADM_ID", "ICD9_CODE"])
    positive: dict[int, set[str]] = defaultdict(set)
    for hadm, code in tqdm(dx[["HADM_ID", "ICD9_CODE"]].itertuples(index=False, name=None),
                           total=len(dx), desc="ICD diagnosis matching", unit="diagnoses",
                           dynamic_ncols=True, position=0, leave=True,
                           disable=not progress):
        positive[int(hadm)].update(lookup.get(str(code).strip(), ()))
    rows = []
    for st in tqdm(cohort.itertuples(index=False), total=len(cohort),
                   desc="Phenotyping ICU samples", unit="stays", dynamic_ncols=True,
                   position=0, leave=True, disable=not progress):
        present = positive.get(int(st.HADM_ID), set())
        rows.append({"STAY": st.STAY, **{n: int(n in present) for n in names}})
    pd.DataFrame(rows, columns=["STAY", *names]).to_csv(label_dir / "phenotyping.csv", index=False)
    return names


def make_readmission(cohort: pd.DataFrame, all_icu: pd.DataFrame, label_dir: Path,
                     progress: bool = True):
    by_patient: dict[int, list[tuple[pd.Timestamp, pd.Timestamp, int, int]]] = defaultdict(list)
    for r in all_icu.itertuples(index=False):
        by_patient[int(r.SUBJECT_ID)].append((r.INTIME, r.OUTTIME, int(r.ICUSTAY_ID), int(r.HADM_ID)))
    for seq in by_patient.values():
        seq.sort(key=lambda x: (x[0], x[2]))
    rows = []
    for r in tqdm(cohort.itertuples(index=False), total=len(cohort),
                  desc="Readmission ICU samples", unit="stays", dynamic_ncols=True,
                  position=0, leave=True, disable=not progress):
        timeline = by_patient[int(r.SUBJECT_ID)]
        starts = [x[0] for x in timeline]
        # Any DIFFERENT ICU stay ID, including a stay whose next INTIME
        # equals this OUTTIME, counts as a newly recorded ICU stay.
        pos = bisect.bisect_left(starts, r.OUTTIME)
        while pos < len(timeline) and timeline[pos][2] == int(r.ICUSTAY_ID):
            pos += 1
        next_entry = timeline[pos] if pos < len(timeline) else None
        hours = (next_entry[0] - r.OUTTIME).total_seconds() / 3600 if next_entry else None
        # ICU death is a competing outcome, not a clean negative.
        eligible = not bool(r.IN_ICU_MORTALITY)
        obj = {
            "STAY": r.STAY, "ICUSTAY_ID": int(r.ICUSTAY_ID),
            "ELIGIBLE": int(eligible),
            "NEXT_ICUSTAY_ID": next_entry[2] if next_entry else "",
            "NEXT_HADM_ID": next_entry[3] if next_entry else "",
            "SAME_HADM_NEXT_ICU": int(next_entry[3] == int(r.HADM_ID)) if next_entry else 0,
            "HOURS_TO_NEXT_ICU": round(hours, 4) if hours is not None else "",
        }
        for window, cname in ((48, "48h"), (168, "7d"), (336, "14d"), (720, "30d")):
            obj[f"READMISSION_{cname}"] = int(hours <= window) if eligible and hours is not None else (0 if eligible else "")
        rows.append(obj)
    pd.DataFrame(rows).to_csv(label_dir / "icu_readmission.csv", index=False)
    return len(rows)


def check_config_mapping_consistency(admin_map: dict, med_config) -> None:
    """Prevent silently using an embedded medication config from a different Mapping."""
    from_config = med_config.SOURCE_MAPPING
    mismatches = []
    for (table, id_type, sid), name in admin_map.items():
        config_name = from_config.get(("MIMIC3", table, id_type, sid))
        if config_name != name:
            mismatches.append((table, sid, name, config_name))
    if mismatches:
        raise ValueError(
            "unified_medication_config.py and Mapping_medication.csv disagree for "
            f"{len(mismatches)} MIMIC3 source IDs (first five: {mismatches[:5]}). "
            "Regenerate the medication config from your final Mapping before extracting."
        )


def extract_observations(raw_dir: Path, cohort: pd.DataFrame, mapping: dict[str, str],
                         recipes: dict, sink: ParquetSink, size: int,
                         audit: Counter, first_hour: dict[str, float],
                         progress: bool = True) -> None:
    print("[Observations] LABEVENTS and CHARTEVENTS with unified feature config", flush=True)
    known = set(mapping)
    for filename in ("LABEVENTS.csv", "CHARTEVENTS.csv"):
        raw_path = find_raw(raw_dir, filename)
        buffer: list[dict] = []
        cols = ["SUBJECT_ID", "HADM_ID", "ITEMID", "CHARTTIME", "VALUE", "VALUENUM", "VALUEUOM"]
        if filename.startswith("CHART"):
            cols.append("ICUSTAY_ID")
        n_read = 0
        linked_stays, clean_stays = set(), set()
        metrics = {"total_samples": len(cohort), "linked_samples": 0,
                   "clean_samples": 0, "kept_events": 0}
        for chunk in _chunk_read(raw_path, usecols=cols, size=size,
                                 progress_label=filename, progress=progress,
                                 sample_metrics=metrics):
            n_read += len(chunk)
            chunk["ITEMID"] = pd.to_numeric(chunk["ITEMID"], errors="coerce")
            selected = chunk[chunk["ITEMID"].notna() & chunk["ITEMID"].astype("Int64").astype(str).isin(known)]
            audit[f"{filename}_mapped_raw"] += len(selected)
            if selected.empty:
                continue
            linked = attach_stays(selected, cohort, "CHARTTIME")
            audit[f"{filename}_icu_linked"] += len(linked)
            if linked.empty:
                continue
            linked_stays.update(linked["STAY"].unique())
            metrics["linked_samples"] = len(linked_stays)
            for row in linked.itertuples(index=False):
                itemid = norm_id(row.ITEMID)
                name = mapping.get(itemid)
                cfg = recipes.get(name)
                if cfg is None:
                    audit["observation_unconfigured"] += 1
                    continue
                clean = classify_observation(row.VALUE, row.VALUENUM, row.VALUEUOM, cfg)
                if clean is None:
                    audit["observation_invalid_unit_or_value"] += 1
                    continue
                value, unit = clean
                h = float(row.HOURS)
                buffer.append({
                    "STAY": row.STAY, "HOURS": h, "NAME": name,
                    "FEATURE_TYPE": cfg.get("feature_type", ""),
                    "VALUE": value, "STANDARD_UNIT": unit,
                    "SOURCE_TABLE": filename[:-4], "SOURCE_ID": itemid,
                })
                first_hour[row.STAY] = min(first_hour.get(row.STAY, math.inf), h)
                clean_stays.add(row.STAY)
                _flush(sink, buffer)
            metrics["clean_samples"] = len(clean_stays)
            metrics["kept_events"] = sink.total + len(buffer)
        sink.write(buffer)
        audit[f"{filename}_raw_rows"] = n_read
        audit[f"{filename}_linked_icu_samples"] = len(linked_stays)
        audit[f"{filename}_clean_icu_samples"] = len(clean_stays)
        _progress(filename, n_read)


def extract_medications(raw_dir: Path, cohort: pd.DataFrame, admin_mapping: dict,
                        medication_config, sink: ParquetSink, size: int,
                        audit: Counter, first_hour: dict[str, float],
                        progress: bool = True) -> None:
    print("[Medications] Actual documented administrations only", flush=True)
    for table in ("INPUTEVENTS_MV", "INPUTEVENTS_CV"):
        keys = {sid for (tbl, idt, sid) in admin_mapping if tbl == table and idt == "ITEMID"}
        if not keys:
            continue
        path = find_raw(raw_dir, table + ".csv")
        tcol = "STARTTIME" if table == "INPUTEVENTS_MV" else "CHARTTIME"
        buffer: list[dict] = []
        read_count = 0
        linked_stays, clean_stays = set(), set()
        metrics = {"total_samples": len(cohort), "linked_samples": 0,
                   "clean_samples": 0, "kept_events": 0}
        for chunk in _chunk_read(path, size=size, progress_label=table,
                                 progress=progress, sample_metrics=metrics):
            read_count += len(chunk)
            if "ITEMID" not in chunk or tcol not in chunk:
                raise ValueError(f"Missing ITEMID/{tcol} in {path}")
            subset = chunk[chunk["ITEMID"].map(norm_id).isin(keys)]
            audit[f"{table}_mapped_raw"] += len(subset)
            if subset.empty:
                continue
            linked = attach_stays(subset, cohort, tcol)
            audit[f"{table}_icu_linked"] += len(linked)
            linked_stays.update(linked["STAY"].unique())
            metrics["linked_samples"] = len(linked_stays)
            for row in linked.itertuples(index=False):
                raw = _rowdict(row)
                itemid = norm_id(raw["ITEMID"])
                expected = admin_mapping.get((table, "ITEMID", itemid))
                result = medication_config.classify_medication_event("MIMIC3", table, raw)
                action = result.get("action")
                if action not in {"KEEP_VALUE", "KEEP_NAME_ONLY"} or result.get("standard_name") != expected:
                    audit[f"{table}_dropped_or_mismatched"] += 1
                    continue
                h = float(raw["HOURS"])
                buffer.append({
                    "STAY": raw["STAY"], "HOURS": h,
                    "NAME": expected, "ACTION": action,
                    "VALUE": result.get("value") if action == "KEEP_VALUE" else None,
                    "UNIT": result.get("unit") if action == "KEEP_VALUE" else None,
                    "QUANTITY_TYPE": result.get("quantity_type") if action == "KEEP_VALUE" else None,
                    "SOURCE_TABLE": table, "SOURCE_ID": itemid,
                    "EVIDENCE": str(result.get("reason", "")),
                })
                audit[f"medication_{action}"] += 1
                first_hour[raw["STAY"]] = min(first_hour.get(raw["STAY"], math.inf), h)
                clean_stays.add(raw["STAY"])
                _flush(sink, buffer)
            metrics["clean_samples"] = len(clean_stays)
            metrics["kept_events"] = sink.total + len(buffer)
        sink.write(buffer)
        audit[f"{table}_raw_rows"] = read_count
        audit[f"{table}_linked_icu_samples"] = len(linked_stays)
        audit[f"{table}_clean_icu_samples"] = len(clean_stays)
        _progress(table, read_count)


def extract_procedures(raw_dir: Path, cohort: pd.DataFrame, procedure_config,
                       proc_mapping: dict, event_sink: ParquetSink,
                       cont_sink: ParquetSink, size: int, audit: Counter,
                       first_hour: dict[str, float], progress: bool = True) -> None:
    print("[Procedures] Verified procedures and continuous duration (hours)", flush=True)
    ids = {sid for (db, sid) in proc_mapping if db == "MIMIC3"}
    if not ids:
        return
    path = find_raw(raw_dir, "PROCEDUREEVENTS_MV.csv")
    event_buf, cont_buf = [], []
    n_read = 0
    linked_stays, clean_stays = set(), set()
    metrics = {"total_samples": len(cohort), "linked_samples": 0,
               "clean_samples": 0, "kept_events": 0}
    for chunk in _chunk_read(path, size=size, progress_label="PROCEDUREEVENTS_MV",
                             progress=progress, sample_metrics=metrics):
        n_read += len(chunk)
        if "ITEMID" not in chunk or "STARTTIME" not in chunk:
            raise ValueError("PROCEDUREEVENTS_MV needs ITEMID and STARTTIME")
        subset = chunk[chunk["ITEMID"].map(norm_id).isin(ids)]
        audit["procedure_mapped_raw"] += len(subset)
        if subset.empty:
            continue
        linked = attach_stays(subset, cohort, "STARTTIME")
        linked_stays.update(linked["STAY"].unique())
        metrics["linked_samples"] = len(linked_stays)
        for row in linked.itertuples(index=False):
            raw = _rowdict(row)
            normalized = procedure_config.normalize_procedure_record(
                database="MIMIC3", record=raw, mapping=proc_mapping,
                subject_id=raw["SUBJECT_ID"], stay_id=raw["ICUSTAY_ID_linked"],
                icu_intime=raw["INTIME"], icu_outtime=raw["OUTTIME"],
                source_table="PROCEDUREEVENTS_MV",
            )
            if not normalized:
                audit["procedure_invalid_status_or_time"] += 1
                continue
            typ = normalized["PROCEDURE_TYPE"]
            h = float(raw["HOURS"])
            endhour = None
            duration = None
            if typ == "CONTINUOUS":
                clipped_end = normalized["interval_end"]
                endhour = (pd.Timestamp(clipped_end) - raw["INTIME"]).total_seconds() / 3600
                duration = float(normalized["duration_hours"])
            record = {
                "STAY": raw["STAY"], "HOURS": h, "NAME": normalized["NAME"],
                "PROCEDURE_TYPE": typ, "END_HOURS": endhour,
                "DURATION_HOURS": duration, "SOURCE_ID": norm_id(raw["ITEMID"]),
            }
            if typ == "CONTINUOUS":
                cont_buf.append(record)
                _flush(cont_sink, cont_buf)
            else:
                event_buf.append(record)
                _flush(event_sink, event_buf)
            audit[f"procedure_{typ.lower()}_kept"] += 1
            first_hour[raw["STAY"]] = min(first_hour.get(raw["STAY"], math.inf), h)
            clean_stays.add(raw["STAY"])
        metrics["clean_samples"] = len(clean_stays)
        metrics["kept_events"] = event_sink.total + cont_sink.total + len(event_buf) + len(cont_buf)
    event_sink.write(event_buf)
    cont_sink.write(cont_buf)
    audit["PROCEDUREEVENTS_MV_raw_rows"] = n_read
    audit["PROCEDUREEVENTS_MV_linked_icu_samples"] = len(linked_stays)
    audit["PROCEDUREEVENTS_MV_clean_icu_samples"] = len(clean_stays)
    _progress("PROCEDUREEVENTS_MV", n_read)


def extract_prescription_labels(raw_dir: Path, cohort: pd.DataFrame, mapping: dict,
                                labels_dir: Path, size: int, audit: Counter,
                                sink: ParquetSink, progress: bool = True) -> list[str]:
    """MIMIC3 PRESCRIPTIONS NDCs => binary 'Rx started during ICU date window'.

    MIMIC-III STARTDATE is typically date-granular, so never manufacture an
    exact hour. Ambiguous same-day multi-ICU-stay orders are dropped entirely.
    This is a retrospective ICU-prescription label, NOT a future-24h target.
    """
    print("[Rx labels] PRESCRIPTIONS as label evidence only; not input", flush=True)
    ndc_to_name = {sid: name for (table, kind, sid), name in mapping.items()
                   if table == "PRESCRIPTIONS" and kind == "NDC"}
    if len(ndc_to_name) != len(mapping):
        raise ValueError("MIMIC3 prescription mapping must contain only PRESCRIPTIONS/NDC keys")
    names = sorted(set(ndc_to_name.values()))
    n = len(cohort)
    med_index = {name: ix for ix, name in enumerate(names)}
    stay_index = {stay: ix for ix, stay in enumerate(cohort["STAY"])}
    dense = np.zeros((n, len(names)), dtype=np.int8)
    # Full date / stay matching using dates, never impute hour 00:00 as Rx time.
    st = cohort[["SUBJECT_ID", "HADM_ID", "STAY", "INTIME", "OUTTIME"]].copy()
    st["START_DAY"] = st["INTIME"].dt.normalize()
    st["END_DAY"] = st["OUTTIME"].dt.normalize()
    rx_path = find_raw(raw_dir, "PRESCRIPTIONS.csv")
    raw_n = 0
    buffer: list[dict] = []
    linked_stays, clean_stays = set(), set()
    metrics = {"total_samples": len(cohort), "linked_samples": 0,
               "clean_samples": 0, "kept_events": 0}
    for chunk in _chunk_read(rx_path, size=size, dtype={"NDC": str},
                             progress_label="PRESCRIPTIONS (label only)",
                             progress=progress, sample_metrics=metrics):
        raw_n += len(chunk)
        if not {"SUBJECT_ID", "HADM_ID", "NDC", "STARTDATE"}.issubset(chunk.columns):
            raise ValueError("MIMIC3 PRESCRIPTIONS missing NDC/STARTDATE/HADM_ID/SUBJECT_ID")
        chunk["NDC"] = chunk["NDC"].map(norm_ndc)
        subset = chunk[chunk["NDC"].isin(ndc_to_name)].copy()
        audit["rx_mapped_raw"] += len(subset)
        if subset.empty:
            continue
        subset["STARTDATE"] = dt(subset["STARTDATE"]).dt.normalize()
        subset = subset.dropna(subset=["STARTDATE", "HADM_ID", "SUBJECT_ID"])
        subset["_rx_row"] = np.arange(len(subset), dtype=np.int64)
        subset["HADM_ID"] = pd.to_numeric(subset["HADM_ID"], errors="coerce")
        subset["SUBJECT_ID"] = pd.to_numeric(subset["SUBJECT_ID"], errors="coerce")
        joined = subset.merge(st, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        if joined.empty:
            continue
        valid = joined["STARTDATE"].between(joined["START_DAY"], joined["END_DAY"])
        if "ENDDATE" in joined:
            endday = dt(joined["ENDDATE"]).dt.normalize()
            valid &= endday.isna() | (endday >= joined["STARTDATE"])
        joined = joined.loc[valid].copy()
        if joined.empty:
            continue
        linked_stays.update(joined["STAY"].unique())
        metrics["linked_samples"] = len(linked_stays)
        # If multiple ICU stays share the same prescription start day, no
        # timestamp exists to reliably assign the prescription to one stay.
        hit_n = joined.groupby("_rx_row")["STAY"].transform("nunique")
        audit["rx_ambiguous_patient_rows"] += int(joined.loc[hit_n > 1, "_rx_row"].nunique())
        joined = joined[hit_n == 1]
        for x in joined.itertuples(index=False):
            name = ndc_to_name.get(x.NDC)
            if not name:
                continue
            dense[stay_index[x.STAY], med_index[name]] = 1
            clean_stays.add(x.STAY)
            buffer.append({
                "STAY": x.STAY, "NAME": name, "NDC": x.NDC,
                "PRESCRIPTION_START_DATE": x.STARTDATE.strftime("%Y-%m-%d"),
                "TIME_PRECISION": "day",
            })
            _flush(sink, buffer)
        metrics["clean_samples"] = len(clean_stays)
        metrics["kept_events"] = sink.total + len(buffer)
    sink.write(buffer)
    audit["PRESCRIPTIONS_raw_rows"] = raw_n
    audit["PRESCRIPTIONS_linked_icu_samples"] = len(linked_stays)
    audit["PRESCRIPTIONS_clean_icu_samples"] = len(clean_stays)
    audit["rx_unique_positive_stay_medication_pairs"] = int(dense.sum())
    out = pd.DataFrame(dense, columns=names)
    out.insert(0, "STAY", cohort["STAY"].values)
    out.to_csv(labels_dir / "medication_prescription_binary.csv", index=False)
    print(f"    MIMIC3 prescription-label classes: {len(names)}, positives: {int(dense.sum()):,}")
    return names


# Shared by MIMIC3 and MIMIC4. See audit_mimic34_temporal.py.
TEMPORAL_POLICY_VERSION = "strict_icu_death_24h_complete_window_v2_los_outtime_v1"
TEMPORAL_EPS_HOURS = 1e-6


def _death_evidence(r) -> dict:
    """Use original ADMISSIONS.DEATHTIME plus hospital death flag, not inferred end times.

    DEATHTIME is hospital death time, NOT intrinsically an ICU death. ICU death
    evidence requires hospital death == 1 and DEATHTIME within [INTIME,OUTTIME].
    Report any contradiction rather than inventing a death timestamp.
    """
    total = float(r.LOS_HOURS)
    raw_status = r.IN_HOSPITAL_MORTALITY
    try:
        status = int(raw_status) if pd.notna(raw_status) else None
    except (TypeError, ValueError):
        status = None
    dt_raw = r.DEATHTIME
    death_h = None
    if pd.notna(dt_raw):
        death_h = (pd.Timestamp(dt_raw).to_pydatetime() -
                   pd.Timestamp(r.INTIME).to_pydatetime()).total_seconds() / 3600.0
        if not math.isfinite(death_h):
            death_h = None
    contradiction = (status not in (0, 1) or
                     (death_h is not None and status == 0) or
                     (death_h is not None and death_h < -TEMPORAL_EPS_HOURS) or
                     (int(r.IN_ICU_MORTALITY) == 1 and
                      (status != 1 or death_h is None or
                       death_h > total + TEMPORAL_EPS_HOURS)))
    trusted_icu_death = bool(not contradiction and status == 1 and death_h is not None and
                             -TEMPORAL_EPS_HOURS <= death_h <= total + TEMPORAL_EPS_HOURS)
    # Hospital survivors without a recorded death time OR a death proven after
    # ICU departure allow a complete 24h ICU death-negative window.
    reliable_no_icu_death = bool(not contradiction and
                                 (status == 0 and death_h is None or
                                  status == 1 and death_h is not None and death_h > total + TEMPORAL_EPS_HOURS))
    return {"status": status, "death_h": death_h, "contradiction": bool(contradiction),
            "trusted_icu_death": trusted_icu_death,
            "reliable_no_icu_death": reliable_no_icu_death,
            "icu_end_h": min(total, max(0.0, death_h)) if trusted_icu_death else total}


def _decomp_value(evidence: dict, t: float, total_h: float) -> float | None:
    """Strict future 24h *ICU death*; nulls are OMITTED from hourly Parquet.

    1: hospital death corroborated by an ICU-contained DEATHTIME and
       0 < death-t <= 24h.
    0: complete ICU risk window t+24 <= ICU end and sufficiently known
       hospital outcome/death time to rule out ICU death in (t,t+24].
    Otherwise: unknown/censored, never imputed as 0.
    """
    if evidence["contradiction"]:
        return None
    h = evidence["death_h"]
    if evidence["trusted_icu_death"]:
        if t >= h - TEMPORAL_EPS_HOURS:
            return None
        delta = h - t
        if 0 < delta <= DECOMP_HORIZON_HOURS + TEMPORAL_EPS_HOURS:
            return 1.0
        if t + DECOMP_HORIZON_HOURS <= h + TEMPORAL_EPS_HOURS:
            return 0.0
        return None
    if evidence["reliable_no_icu_death"] and t + DECOMP_HORIZON_HOURS <= total_h + TEMPORAL_EPS_HOURS:
        return 0.0
    return None


def build_temporal_labels(cohort: pd.DataFrame, first_hour: dict[str, float],
                          labels_dir: Path, sample_rate: float, audit: Counter,
                          los_sink: ParquetSink, decomp_sink: ParquetSink,
                          progress: bool = True) -> None:
    """MIMIC3/MIMIC4 shared mortality landmark, OUTTIME-defined ICU LOS and ICU-death labels.

    The original 48h task remains *eventual in-hospital mortality assessed at 48h*.
    ICU-death decompensation is distinct from hospital mortality and uses only
    corroborated timestamp evidence. The data source is never overwritten.
    """
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive finite number")
    print(f"[Temporal labels] {TEMPORAL_POLICY_VERSION}", flush=True)
    mortality = []
    los_buf, decomp_buf = [], []
    for r in tqdm(cohort.itertuples(index=False), total=len(cohort),
                  desc="LOS/decomp ICU samples", unit="stays", dynamic_ncols=True,
                  position=0, leave=True, disable=not progress):
        stay = r.STAY
        total_h = float(r.LOS_HOURS)
        first = first_hour.get(stay, math.inf)
        if not math.isfinite(total_h) or total_h <= 0:
            audit["temporal_invalid_los_stays"] += 1
            continue
        ev = _death_evidence(r)
        if ev["contradiction"]:
            audit["temporal_death_evidence_conflicts_stays"] += 1
        if ev["status"] == 1 and ev["death_h"] is None:
            audit["temporal_hospital_death_missing_time_stays"] += 1
        if ev["trusted_icu_death"]:
            audit["temporal_trusted_icu_death_stays"] += 1

        if total_h >= 48 and first <= 48:
            # Do not use data from a patient already dead at the landmark.
            known_dead_by_landmark = bool(ev["death_h"] is not None and
                                          ev["death_h"] <= 48 + TEMPORAL_EPS_HOURS)
            if known_dead_by_landmark or ev["contradiction"]:
                audit["mortality48_skipped_early_death_or_conflict"] += 1
            elif ev["status"] in (0, 1):
                mortality.append({"STAY": stay, "PERIOD_LENGTH_HOURS": 48.,
                                  "Y_TRUE": float(ev["status"])})
                if ev["status"] == 1 and ev["death_h"] is None:
                    audit["mortality48_positive_missing_death_timestamp"] += 1
            else:
                audit["mortality48_skipped_unknown_outcome"] += 1
        if not math.isfinite(first):
            audit["stay_without_any_input_event"] += 1
            continue

        end_h = float(ev["icu_end_h"])
        # The trusted ICU-death boundary limits WHICH prediction times are valid.
        # The LOS target itself must always end at ICU OUTTIME, not DEATHTIME.
        # Do not generate predictions at/after ICU discharge or trusted death.
        for t0 in np.arange(0.0, total_h, sample_rate):
            t = float(round(float(t0), 4))
            if t <= MIN_PREDICTION_HOURS or t <= first or t >= end_h - TEMPORAL_EPS_HOURS:
                continue
            remaining = total_h - t  # ICU OUTTIME - landmark; NEVER death_h - t
            if remaining <= 0:
                continue
            los_buf.append({"STAY": stay, "PERIOD_LENGTH_HOURS": t,
                            "Y_TRUE": float(round(remaining, 4))})
            _flush(los_sink, los_buf)
            y = _decomp_value(ev, t, total_h)
            if y is None:
                audit["decomp_unknown_or_censored_points"] += 1
                continue
            decomp_buf.append({"STAY": stay, "PERIOD_LENGTH_HOURS": t,
                               "Y_TRUE": y})
            audit["decomp_positive_rows" if y == 1.0 else "decomp_negative_rows"] += 1
            _flush(decomp_sink, decomp_buf)
    los_sink.write(los_buf)
    decomp_sink.write(decomp_buf)
    pd.DataFrame(mortality, columns=["STAY", "PERIOD_LENGTH_HOURS", "Y_TRUE"]).to_csv(
        labels_dir / "mortality_48h.csv", index=False)
    audit["mortality_48h_samples"] = len(mortality)
    audit["los_temporal_samples"] = los_sink.total
    audit["decomp_temporal_samples"] = decomp_sink.total


def save_input_static(cohort: pd.DataFrame, input_dir: Path, audit_dir: Path):
    static_cols = ["STAY", "AGE", "GENDER", "RACE_ETHNICITY",
                   "ADMISSION_TYPE", "ICU_TYPE", "PRIOR_ICU_STAYS"]
    cohort[static_cols].to_csv(input_dir / "static.csv", index=False)
    # Metadata (especially outcome / death time) must not be used as input.
    metadata_cols = ["STAY", "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "INTIME", "OUTTIME",
                     "ADMITTIME", "DISCHTIME", "DEATHTIME", "IN_ICU_MORTALITY",
                     "IN_HOSPITAL_MORTALITY", "LOS_HOURS", "FIRST_CAREUNIT", "LAST_CAREUNIT"]
    cohort[metadata_cols].to_csv(audit_dir / "cohort_metadata_NOT_INPUT.csv", index=False)



def write_procedure_duration_summary(parquet_path: Path, output_path: Path) -> None:
    """Merge overlapping CONTINUOUS intervals per STAY and NAME (hours)."""
    df = pq.read_table(str(parquet_path), columns=["STAY", "NAME", "HOURS", "END_HOURS"]).to_pandas()
    merged_rows = []
    for (stay, name), group in df.groupby(["STAY", "NAME"], sort=True):
        intervals = sorted((float(a), float(b)) for a, b in
                           zip(group["HOURS"], group["END_HOURS"]) if pd.notna(a) and pd.notna(b) and b > a)
        if not intervals:
            continue
        total_h = 0.
        left, right = intervals[0]
        for a, b in intervals[1:]:
            if a <= right:
                right = max(right, b)
            else:
                total_h += right - left
                left, right = a, b
        total_h += right - left
        merged_rows.append({"STAY": stay, "NAME": name,
                            "DURATION_HOURS": round(total_h, 4),
                            "RAW_INTERVAL_COUNT": len(intervals)})
    pd.DataFrame(merged_rows, columns=["STAY", "NAME", "DURATION_HOURS", "RAW_INTERVAL_COUNT"]).to_csv(
        output_path, index=False)


def validate_dependencies(raw_dir: Path, mapping_dir: Path):
    files = [
        "PATIENTS.csv", "ADMISSIONS.csv", "ICUSTAYS.csv", "DIAGNOSES_ICD.csv",
        "LABEVENTS.csv", "CHARTEVENTS.csv", "INPUTEVENTS_MV.csv",
        "INPUTEVENTS_CV.csv", "PROCEDUREEVENTS_MV.csv", "PRESCRIPTIONS.csv",
    ]
    for file in files:
        find_raw(raw_dir, file)
    for file in (
        "Mapping_observation.csv", "Mapping_medication.csv", "Mapping_medication_label.csv",
        "Mapping_procedure.csv", "core_disease_config_icd10.yaml",
        "unified_medication_config.py", "procedure_config.py",
    ):
        required_file(mapping_dir, file)
    config = mapping_dir / "unified_feature_config.py"
    if not config.is_file():
        raise FileNotFoundError(
            f"Runtime observation configuration not found: {config}. "
            "observation_config.py is a generator, not FEATURE_RECIPES.")
    return config


def run(*, raw_dir: Path, mapping_dir: Path, output_dir: Path, seed: int = 42,
        train_ratio: float = 0.8, split_unit: str = "stay", chunk_size: int = 300_000,
        sample_rate: float = 1., force: bool = False,
        progress: bool = True) -> None:
    raw_dir, mapping_dir, output_dir = map(Path, (raw_dir, mapping_dir, output_dir))
    feature_config_path = validate_dependencies(raw_dir, mapping_dir)
    obs_cfg = load_module(feature_config_path, "harmoicu_observation_config")
    med_cfg = load_module(mapping_dir / "unified_medication_config.py", "harmoicu_medication_config")
    proc_cfg = load_module(mapping_dir / "procedure_config.py", "harmoicu_procedure_config")
    recipes = getattr(obs_cfg, "FEATURE_RECIPES", None)
    if not isinstance(recipes, dict):
        raise ValueError(f"{feature_config_path} must expose FEATURE_RECIPES")

    obs_mapping = observation_map(mapping_dir / "Mapping_observation.csv")
    admin_map = json_mapping(mapping_dir / "Mapping_medication.csv", {"INPUTEVENTS_MV", "INPUTEVENTS_CV"})
    rx_map = json_mapping(mapping_dir / "Mapping_medication_label.csv", {"PRESCRIPTIONS"})
    procedure_map = proc_cfg.load_mapping(mapping_dir / "Mapping_procedure.csv")
    check_config_mapping_consistency(admin_map, med_cfg)
    missing_recipes = sorted(set(obs_mapping.values()) - set(recipes))
    if missing_recipes:
        raise ValueError(f"Observation concepts missing from FEATURE_RECIPES: {missing_recipes}")

    if output_dir.exists() and not force:
        raise RuntimeError(f"Output already exists: {output_dir}. Use --force to replace it.")
    temp_dir = output_dir.with_name(output_dir.name + "__INCOMPLETE")
    if temp_dir.exists():
        if not force:
            raise RuntimeError(
                f"Incomplete previous output exists: {temp_dir}. "
                "Rerun with --force to discard unfinished files and restart.")
        print(f"[HarmoICU] --force: clearing incomplete prior output: {temp_dir}", flush=True)
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True)
    input_dir, labels_dir = temp_dir / "Input", temp_dir / "Label"
    split_dir, audit_dir = temp_dir / "Split", temp_dir / "Audit"
    for folder in (input_dir, labels_dir, split_dir, audit_dir):
        folder.mkdir()

    sinks = {
        "observation": ParquetSink(input_dir / "observations.parquet", INPUT_OBS_SCHEMA),
        "medication": ParquetSink(input_dir / "medications.parquet", INPUT_MED_SCHEMA),
        "procedure_event": ParquetSink(input_dir / "procedure_events.parquet", INPUT_PROC_SCHEMA),
        "procedure_continuous": ParquetSink(input_dir / "procedure_continuous.parquet", INPUT_PROC_SCHEMA),
        "prescription_source": ParquetSink(labels_dir / "prescription_events.parquet", RX_SCHEMA),
        "los": ParquetSink(labels_dir / "los_hourly.parquet", TEMPORAL_LABEL_SCHEMA),
        "decomp": ParquetSink(labels_dir / "decompensation_hourly.parquet", TEMPORAL_LABEL_SCHEMA),
    }
    audit: Counter = Counter()
    try:
        # Stage messages are plain text: a misleading 0/8 *steps* bar does not
        # hide the real unit-of-work counters. Every patient/stay loop has its
        # own actual ICU-sample tqdm, and all large files show distinct stay
        # coverage in addition to bytes/rows processed.
        print("\n[Stage 1/8] Cohort, six static features and random split", flush=True)
        cohort, all_icu = create_cohort(raw_dir, audit, progress=progress)
        if cohort.empty:
            raise RuntimeError("No eligible ICU stays after AGE >= 18 and AGE < 150 filter")
        partitions = make_split(cohort, seed=seed, ratio=train_ratio, unit=split_unit)
        partitions.to_csv(split_dir / "train_test.csv", index=False)
        for partition in ("train", "test"):
            partitions[partitions["PARTITION"] == partition].to_csv(split_dir / f"{partition}_stays.csv", index=False)
        audit["train_stays"] = int((partitions["PARTITION"] == "train").sum())
        audit["test_stays"] = int((partitions["PARTITION"] == "test").sum())
        print(f"    Partitioned {len(cohort):,} ICU stays: {audit['train_stays']:,} train / {audit['test_stays']:,} test", flush=True)
        if split_unit == "stay":
            print("[NOTICE] Stay-level split: same subject may appear in both sets.", flush=True)
        save_input_static(cohort, input_dir, audit_dir)

        print("\n[Stage 2/8] Disease phenotyping", flush=True)
        phenotype_names = save_pheno_labels(raw_dir, mapping_dir, cohort, labels_dir,
                                            progress=progress)
        print(f"    Phenotype samples: {len(cohort):,} stays; classes: {len(phenotype_names)}", flush=True)

        print("\n[Stage 3/8] ICU readmission 48h / 7d / 14d / 30d", flush=True)
        make_readmission(cohort, all_icu, labels_dir, progress=progress)

        first_hour: dict[str, float] = {}
        print("\n[Stage 4/8] Observations (sample coverage + file scan)", flush=True)
        extract_observations(raw_dir, cohort, obs_mapping, recipes,
                             sinks["observation"], chunk_size, audit, first_hour,
                             progress=progress)

        print("\n[Stage 5/8] Medication administrations (sample coverage + file scan)", flush=True)
        extract_medications(raw_dir, cohort, admin_map, med_cfg,
                            sinks["medication"], chunk_size, audit, first_hour,
                            progress=progress)

        print("\n[Stage 6/8] ICU procedures (sample coverage + file scan)", flush=True)
        extract_procedures(raw_dir, cohort, proc_cfg, procedure_map,
                           sinks["procedure_event"], sinks["procedure_continuous"],
                           chunk_size, audit, first_hour, progress=progress)

        print("\n[Stage 7/8] Prescription labels (sample coverage + file scan)", flush=True)
        rx_names = extract_prescription_labels(raw_dir, cohort, rx_map,
                                               labels_dir, chunk_size, audit,
                                               sinks["prescription_source"],
                                               progress=progress)

        print("\n[Stage 8/8] Mortality / LOS / Decompensation sample labels", flush=True)
        build_temporal_labels(cohort, first_hour, labels_dir, sample_rate,
                              audit, sinks["los"], sinks["decomp"],
                              progress=progress)
        for sink in sinks.values():
            sink.close()
        write_procedure_duration_summary(
            input_dir / "procedure_continuous.parquet",
            input_dir / "procedure_continuous_duration_by_stay.csv",
        )
        summary = {
            "database": "MIMIC3", "raw_dir": str(raw_dir),
            "mapping_dir": str(mapping_dir), "seed": seed,
            "split_unit": split_unit, "train_ratio": train_ratio,
            "sample_rate_hours": sample_rate, "chunk_size": chunk_size,
            "temporal_label_policy": TEMPORAL_POLICY_VERSION,
            "cohort_age_policy": "18 <= AGE < 150 (no age deidentification correction)",
            "stay_policy": "One sample per distinct ICUSTAY_ID; multiple stays per admission allowed",
            "readmission_outcome": "Next DISTINCT ICUSTAY_ID after ICU OUTTIME; observed within MIMIC3 only",
            "readmission_windows": ["48h", "7d", "14d", "30d"],
            "readmission_limitation": "No cross-hospital or complete post-discharge follow-up; zero means no observed later MIMIC3 ICU stay",
            "medication_label_definition": "Mapped PRESCRIPTIONS with start DATE within ICU calendar dates; not administered medications",
            "medication_label_time_precision": "DAY (not trustworthy for hourly prediction horizons)",
            "split_warning": "Stay-level random split can put the same patient in both partitions" if split_unit == "stay" else "Patient grouped",
            "observations_concepts": len(set(obs_mapping.values())),
            "prescription_label_concepts": len(rx_names),
            "phenotype_label_concepts": len(phenotype_names),
            "input_parquet_rows": {name: sink.total for name, sink in sinks.items()},
            "counts": dict(sorted(audit.items())),
        }
        (audit_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        with (audit_dir / "counts.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["METRIC", "COUNT"])
            writer.writerows(sorted(audit.items()))
        (audit_dir / "README.txt").write_text(
            "HarmoICU MIMIC3 Stage1\n"
            "Input/: six static covariates and cleaned observation/medication/procedure events.\n"
            "Label/: phenotyping, 48h mortality, hourly LOS, hourly decompensation,\n"
            "        ICU readmission (48h,7d,14d,30d), prescription 0/1 labels.\n"
            "        Prescription source events are LABEL evidence, not model input.\n"
            "Split/: random train/test STAY lists; NO LABEL stratification.\n"
            "Audit/: counts and metadata (future outcomes, NOT INPUT).\n\n"
            "Important: MIMIC3 RX STARTDATE is only reliable at DATE precision;\n"
            "          a future fixed-hour medication target needs an explicit new rule.\n"
            "Important: procedure continuous durations are hourly and clipped to ICU;\n"
            "          multiple overlapping intervals must be unioned when summarizing.\n"
            "Important: medication numeric values from config might be DOSE or RATE;\n"
            "          UNIT and QUANTITY_TYPE must remain attached.\n"
            "Temporal policy: strict ICU-death timestamps, 24h complete negative followup, censor post-death.\n"
            "Important: ICU readmission 0 means no return recorded in this database,\n"
            "          not guaranteed 30-day follow-up at other institutions.\n",
            encoding="utf-8",
        )
        # Publish only after all processing and output creation succeeds.
        if output_dir.exists():
            shutil.rmtree(output_dir)
        temp_dir.rename(output_dir)
        print(f"\n[DONE] MIMIC3 Stage1: {len(cohort):,} ICU stays, "
              f"{audit['train_stays']:,} train / {audit['test_stays']:,} test")
        print(f"[DONE] Output: {output_dir}")
    except Exception:
        for sink in sinks.values():
            try:
                sink.close()
            except Exception:
                pass
        print(f"[FAILED] Partial files remain at: {temp_dir} (inspect and remove before retrying)")
        raise
