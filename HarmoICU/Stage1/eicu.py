#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage 1 | eICU Collaborative Research Database (eICU-CRD).

One PATIENTUNITSTAYID per independent ICU sample. Uses eICU offsets in MINUTES
from ICU admission (0); unlike MIMIC, absolute admission datetimes are not
available. Does NOT create artificial timestamps or infer hour-of-death.

Requires the eight-library FINAL Mapping/Config files in HarmoICU/mapping.
Reusable output schemas and launcher interface are imported from mimic3.py;
MIMIC-III source files are never accessed.

Inputs: age, gender, race/ethnicity, admission type, unit type, prior ICU stays;
        harmonized observations from lab/nurseCharting/respiratoryCharting/
        vitalPeriodic; confirmed infusionDrug administration per med config.
Labels: hospital mortality at 48h landmark; hourly remaining ICU LOS;
        phenotyping ICD-9; within-hospital ICU return 48h/7d/14d/30d;
        medication orders (medication table) as binary Rx labels.
        Hourly decompensation is UNLABELLED (no exact death time).
Procedures: empty, because final strict mapping has no eICU source IDs.

No legacy single-unit-stay admission restriction or density/gap thresholds.
No hospital readmission or ICU discharge destination label.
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
import yaml
from tqdm.auto import tqdm

from . import mimic3 as common

WINDOWS = ((48, "48h"), (168, "7d"), (336, "14d"), (720, "30d"))
# This is an observed SAME-HOSPITAL ICU RETURN label, not 30-day hospital
# readmission. eICU stepdown/other and transfer denote unit segments, and
# cannot establish a genuine clinical re-admission by themselves.
READMISSION_RULE_VERSION = "explicit_readmit_same_hadm_v1"
READMIT_CONFIRMING_TYPE = "readmit"
INELIGIBLE_INDEX_TYPES = {"stepdown/other", "pre-admit", "readmit for undo", "transfer"}
UNCERTAIN_NEXT_TYPES = {"admit", "pre-admit", "transfer", "readmit for undo", ""}

INPUT_TABLES = ("lab", "nursecharting", "respiratorycharting", "vitalperiodic", "vitalaperiodic")
SOURCE_NAME = {
    "lab": "lab", "nursecharting": "nurseCharting",
    "respiratorycharting": "respiratoryCharting",
    "vitalperiodic": "vitalPeriodic", "vitalaperiodic": "vitalAperiodic",
}
SOURCE_OFFSETS = {
    "lab": "labresultoffset", "nursecharting": "nursingchartoffset",
    "respiratorycharting": "respchartoffset", "vitalperiodic": "observationoffset",
    "vitalaperiodic": "observationoffset",
}
# Units explicitly defined by eICU chart schema/field names. Do not assume
# all unit-less lab records use their standardized units.
VITAL_FIELD_UNIT = {"heartrate": "bpm", "temperature": "Deg. C"}
NURSE_FIELD_UNIT = {"cvp": "mmHg", "non-invasive bp diastolic": "mmHg",
                    "invasive bp diastolic": "mmHg",
                    "non-invasive bp systolic": "mmHg",
                    "invasive bp systolic": "mmHg",
                    "o2 saturation": "%"}
RX_SCHEMA = {
    "STAY": common.STR, "NAME": common.STR, "SOURCE_TABLE": common.STR,
    "HICL": common.STR, "DRUG_NAME": common.STR,
    "DRUG_ORDER_HOURS": common.F64, "TIME_PRECISION": common.STR,
}


def find_source(folder: Path, table: str, required: bool = True) -> Path | None:
    """Case-insensitive lookup, .csv or .csv.gz, root and common subfolders."""
    folder = Path(folder)
    dirs = [folder, folder / "data", folder / "eicu", folder / "eICU"]
    if folder.exists():
        dirs += [p for p in folder.iterdir() if p.is_dir() and "eicu" in p.name.lower()]
    for d in dirs:
        if not d.is_dir():
            continue
        names = {p.name.casefold(): p for p in d.iterdir() if p.is_file()}
        for suffix in (".csv", ".csv.gz"):
            found = names.get((table + suffix).casefold())
            if found is not None:
                return found
    if required:
        raise FileNotFoundError(f"eICU source file missing: {table}.csv[.gz] under {folder}")
    return None


def colnames(path: Path) -> dict[str, str]:
    return {str(x).strip().casefold(): str(x) for x in pd.read_csv(path, nrows=0).columns}


def read_frame(path: Path, required: tuple[str, ...] | list[str], optional=(), dtype=str):
    columns = colnames(path)
    missing = [k for k in required if k.casefold() not in columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    usecols = [columns[k.casefold()] for k in (*required, *optional) if k.casefold() in columns]
    frame = pd.read_csv(path, usecols=usecols, dtype=dtype, low_memory=False)
    frame.columns = frame.columns.str.strip().str.lower()
    return frame


def scan(path: Path, required: tuple[str, ...] | list[str], optional=(),
         size=300_000, progress=True, metrics: dict | None = None):
    columns = colnames(path)
    missing = [k for k in required if k.casefold() not in columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    selection = [columns[k.casefold()] for k in (*required, *optional) if k.casefold() in columns]
    for chunk in common._chunk_read(path, size=size, dtype=str, usecols=selection,
                                   progress_label=path.name, progress=progress,
                                   sample_metrics=metrics):
        chunk.columns = chunk.columns.str.strip().str.lower()
        yield chunk


def text(x: Any) -> str:
    return "" if pd.isna(x) else str(x).strip()


def norm(x: Any) -> str:
    return " ".join(text(x).casefold().split())


def sex(x: Any) -> str:
    s = norm(x)
    return "MALE" if s in {"male", "m"} else "FEMALE" if s in {"female", "f"} else "UNKNOWN"


def race_ethnicity(x: Any) -> str:
    v = norm(x)
    if not v or v in {"unknown", "other/unknown", "declined", "nan"}:
        return "UNKNOWN"
    if v.startswith(("non-hispanic", "not hispanic", "non hispanic")):
        v = v.replace("non-hispanic", "").replace("not hispanic", "").replace("non hispanic", "").strip()
    elif "hispanic" in v or "latino" in v:
        return "HISPANIC_LATINO"
    if "white" in v or "caucasian" in v:
        return "WHITE"
    if "black" in v or "african" in v:
        return "BLACK"
    if "asian" in v:
        return "ASIAN"
    return "OTHER"


def age_eicu(x: Any) -> float:
    """Keep the original eICU age policy: >89 -> 90; no age correction."""
    s = text(x)
    if not s:
        return math.nan
    if ">" in s and "89" in s:
        return 90.0
    m = re.search(r"\d+", s)
    return float(m.group(0)) if m else math.nan


def numeric(x: Any) -> float | None:
    return common.n_value(x)


def normalize_code(x: Any) -> str:
    return re.sub(r"[.\s]", "", text(x).upper())


def load_obs_mapping(path: Path) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = defaultdict(dict)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"UMLS_Name", "eICU_IDs"}.issubset(frame.columns):
        raise ValueError("Mapping_observation.csv requires UMLS_Name and eICU_IDs")
    for row in frame.itertuples(index=False):
        name = row.UMLS_Name.strip()
        for raw in row.eICU_IDs.split("|"):
            if ":" not in raw:
                if raw.strip():
                    raise ValueError(f"Invalid eICU Observation mapping: {raw!r}")
                continue
            tbl, entry = raw.split(":", 1)
            tbl = tbl.casefold().strip()
            key = norm(entry)
            if tbl not in INPUT_TABLES or not key:
                raise ValueError(f"Unsupported eICU Observation source: {raw!r}")
            if key in mapping[tbl] and mapping[tbl][key] != name:
                raise ValueError(f"Ambiguous eICU Observation mapping: {tbl}:{entry}")
            mapping[tbl][key] = name
    return dict(mapping)


def load_med_mapping(path: Path, table_name: str) -> dict[tuple[str, str], str]:
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rd = csv.DictReader(stream)
        if not {"STANDARD_NAME", "eICU_SOURCE_IDENTIFIERS"}.issubset(rd.fieldnames or []):
            raise ValueError(f"{path.name}: missing standard eICU mapping columns")
        for row in rd:
            name = row["STANDARD_NAME"].strip()
            for entry in json.loads(row.get("eICU_SOURCE_IDENTIFIERS") or "[]"):
                table = text(entry.get("source_table")).upper()
                kind = text(entry.get("id_type")).upper()
                sid = text(entry.get("source_id"))
                if table != table_name or not kind or not sid or not name:
                    raise ValueError(f"Unexpected eICU {table_name} mapping: {entry}")
                key = (kind, sid.casefold() if kind not in {"HICL"} else sid)
                if key in result and result[key] != name:
                    raise ValueError(f"Conflicting {table_name} mapping: {key}")
                result[key] = name
    return result


def medication_name(name: Any, mapping: dict[tuple[str, str], str],
                    hicl: Any = "") -> str | None:
    matches = set()
    if text(hicl):
        val = mapping.get(("HICL", common.norm_id(hicl)))
        if val: matches.add(val)
    for kind in ("DRUG_NAME", "ORIGINAL_NAME"):
        val = mapping.get((kind, text(name).casefold()))
        if val: matches.add(val)
    return next(iter(matches)) if len(matches) == 1 else None


def make_cohort(raw_dir: Path, audit: Counter, progress: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    patient = read_frame(find_source(raw_dir, "patient"),
        ("patientunitstayid", "patienthealthsystemstayid", "unitdischargeoffset", "age"),
        ("uniquepid", "gender", "ethnicity", "unittype", "unitadmitsource",
         "hospitaladmitoffset", "hospitaldischargeoffset", "unitdischargestatus",
         "hospitaldischargestatus", "hospitalid", "unitvisitnumber", "unitstaytype",
          "unitdischargelocation"))
    if "uniquepid" not in patient.columns:
        raise ValueError("patient.csv requires uniquepid for patient-level ICU history")
    for c in ("patientunitstayid", "patienthealthsystemstayid", "unitdischargeoffset",
              "hospitaladmitoffset", "hospitaldischargeoffset", "unitvisitnumber", "hospitalid"):
        if c in patient:
            patient[c] = pd.to_numeric(patient[c], errors="coerce")
        else:
            patient[c] = np.nan
    for c in ("gender", "ethnicity", "unittype", "unitadmitsource",
              "unitdischargestatus", "hospitaldischargestatus", "unitstaytype",
              "unitdischargelocation"):
        if c not in patient: patient[c] = ""
    patient["uniquepid"] = patient["uniquepid"].fillna("").astype(str).str.strip()
    patient = patient.dropna(subset=["patientunitstayid", "patienthealthsystemstayid", "unitdischargeoffset"])
    patient = patient[patient.uniquepid.ne("") & patient.unitdischargeoffset.gt(0)].copy()
    patient["patientunitstayid"] = patient.patientunitstayid.astype("int64")
    patient["patienthealthsystemstayid"] = patient.patienthealthsystemstayid.astype("int64")
    patient = patient.drop_duplicates("patientunitstayid", keep="first")
    audit["raw_valid_icustays"] = len(patient)
    # Keep ALL valid distinct unit stays for labels and prior ICU history.
    # Align unit starts within each hospital admission using hospitalAdmitOffset:
    # start (minutes from hospital admission) = -hospitalAdmitOffset.
    patient["ICU_ADMIT_FROM_HOSP_MIN"] = -patient.hospitaladmitoffset
    patient["ICU_END_FROM_HOSP_MIN"] = patient.ICU_ADMIT_FROM_HOSP_MIN + patient.unitdischargeoffset
    # Do not invent ordering across separate hospital admissions without dates.
    patient["PRIOR_ICU_STAYS"] = 0
    groups = patient.groupby(["uniquepid", "patienthealthsystemstayid"], sort=False)
    for _, idx in tqdm(groups.groups.items(), total=len(groups), desc="Cohort ICU stay history",
                       unit="admissions", dynamic_ncols=True, disable=not progress):
        part = patient.loc[idx]
        part = part.sort_values(["ICU_ADMIT_FROM_HOSP_MIN", "unitvisitnumber", "patientunitstayid"],
                                na_position="last")
        count = 0
        for i in part.index:
            patient.loc[i, "PRIOR_ICU_STAYS"] = count if pd.notna(part.loc[i, "ICU_ADMIT_FROM_HOSP_MIN"]) else math.nan
            count += 1
    # For safety, exclude patients whose previous stay count cannot be ordered.
    # Unknown prior ICU stays across unrelated admissions is 0 for the first
    # recorded hospital admission only if guaranteed; here mark UNOBSERVED as -1.
    patient["PRIOR_ICU_STAYS"] = patient.PRIOR_ICU_STAYS.fillna(-1).astype(int)
    patient["AGE"] = [age_eicu(v) for v in tqdm(
        patient.age, total=len(patient), desc="eICU AGE screening", unit="stays",
        dynamic_ncols=True, disable=not progress)]
    eligible = patient[(patient.AGE >= 18) & (patient.AGE < 150)].copy()
    audit["excluded_age"] = len(patient) - len(eligible)
    eligible["STAY"] = "eICU_" + eligible.patientunitstayid.astype(str)
    eligible["SUBJECT_ID"] = eligible.uniquepid
    eligible["HADM_ID"] = eligible.patienthealthsystemstayid
    eligible["ICUSTAY_ID"] = eligible.patientunitstayid
    eligible["LOS_HOURS"] = eligible.unitdischargeoffset / 60.0
    eligible["GENDER"] = eligible.gender.map(sex)
    eligible["RACE_ETHNICITY"] = eligible.ethnicity.map(race_ethnicity)
    eligible["ADMISSION_TYPE"] = eligible.unitadmitsource.fillna("UNKNOWN").astype(str).str.upper()
    eligible["ICU_TYPE"] = eligible.unittype.fillna("UNKNOWN").astype(str).str.upper()
    icu_status = eligible.unitdischargestatus.fillna("").str.strip().str.casefold()
    hosp_status = eligible.hospitaldischargestatus.fillna("").str.strip().str.casefold()
    eligible["IN_ICU_MORTALITY"] = icu_status.map({"expired": 1.0, "alive": 0.0})
    eligible["IN_HOSPITAL_MORTALITY"] = hosp_status.map({"expired": 1.0, "alive": 0.0})
    eligible["HOSPITAL_ADMIT_OFFSET"] = eligible.hospitaladmitoffset
    eligible["HOSPITAL_DISCHARGE_OFFSET"] = eligible.hospitaldischargeoffset
    eligible["HOSPITAL_ID"] = eligible.hospitalid
    eligible["UNIT_VISIT_NUMBER"] = eligible.unitvisitnumber
    eligible["UNIT_STAY_TYPE"] = eligible.unitstaytype
    eligible["UNIT_DISCHARGE_OFFSET"] = eligible.unitdischargeoffset
    eligible = eligible.sort_values(["SUBJECT_ID", "HADM_ID", "UNIT_VISIT_NUMBER", "ICUSTAY_ID"],
                                    na_position="last").reset_index(drop=True)
    audit["eligible_icustays"] = len(eligible)
    audit["eligible_patients"] = eligible.SUBJECT_ID.nunique()
    print(f"    Eligible eICU stays: {len(eligible):,}; patients: {eligible.SUBJECT_ID.nunique():,}", flush=True)
    return eligible, patient


def phenotypes(raw_dir: Path, mapping_dir: Path, cohort: pd.DataFrame,
               labels: Path, size: int, audit: Counter, progress: bool) -> list[str]:
    with (mapping_dir / "core_disease_config_icd10.yaml").open(encoding="utf-8") as f:
        diseases = yaml.safe_load(f) or {}
    names, by_code = [], defaultdict(set)
    for disease, info in diseases.items():
        if not isinstance(info, dict) or info.get("use_in_benchmark", True) is False:
            continue
        names.append(str(disease))
        for code in info.get("codes") or []:
            by_code[normalize_code(code)].add(str(disease))
    if not names:
        raise ValueError("Disease config contains no enabled ICD9 phenotype classes")
    hits = defaultdict(set)
    valid_stays = set(cohort.ICUSTAY_ID.astype(int))
    metrics = {"total_samples": len(cohort), "linked_samples": 0, "clean_samples": 0, "kept_events": 0}
    linked, labeled = set(), set()
    path = find_source(raw_dir, "diagnosis")
    for chunk in scan(path, ("patientunitstayid", "icd9code"), size=size,
                      progress=progress, metrics=metrics):
        chunk["patientunitstayid"] = pd.to_numeric(chunk.patientunitstayid, errors="coerce")
        chunk = chunk[chunk.patientunitstayid.isin(valid_stays)]
        if chunk.empty: continue
        linked.update(chunk.patientunitstayid.dropna().astype(int).tolist())
        metrics["linked_samples"] = len(linked)
        for sid, raw in chunk[["patientunitstayid", "icd9code"]].itertuples(index=False, name=None):
            # eICU sometimes stores a delimited list of ICD-9 codes in one cell.
            for code in re.split(r"[,;|/\s]+", text(raw)):
                if code:
                    matches = by_code.get(normalize_code(code), ())
                    if matches:
                        hits[int(sid)].update(matches)
                        labeled.add(int(sid))
                        audit["diagnosis_matching_codes"] += 1
        metrics["clean_samples"] = len(labeled)
    rows = []
    for x in tqdm(cohort.itertuples(index=False), total=len(cohort),
                  desc="Phenotyping ICU stays", unit="stays", dynamic_ncols=True, disable=not progress):
        present = hits.get(int(x.ICUSTAY_ID), set())
        rows.append({"STAY": x.STAY, **{name: int(name in present) for name in names}})
    pd.DataFrame(rows, columns=["STAY", *names]).to_csv(labels / "phenotyping.csv", index=False)
    audit["phenotyping_labeled_stays"] = len(cohort)
    audit["phenotyping_covered_stays"] = len(labeled)
    return names


def _is_icu_type(value: Any) -> bool:
    """Exclude explicitly designated step-down, virtual/test, or non-ICU units."""
    kind = norm(value)
    if not kind or any(x in kind for x in ("step down", "step-down", "sdu", "virtual", "test icu")):
        return False
    return "icu" in kind or kind in {"ccu", "ccu-cticu", "cticu", "csicu", "sicu", "micu"}


def _direct_icu_transfer(destination: Any) -> bool:
    x = norm(destination)
    return "icu" in x or "critical care unit" in x


def readmission(cohort: pd.DataFrame, all_icu: pd.DataFrame,
                labels: Path, audit: Counter, progress: bool) -> None:
    """Strict, clinically qualified within-hospital ICU return.

    An eICU patientUnitStayID is a unit RECORD, not proof of ICU re-entry.
    A later unitStayType='readmit' within the same hospital admission, after
    the index unit exit, confirms an observed ICU return. `transfer`,
    `stepdown/other`, and `readmit for undo` NEVER independently create a 1.
    We search ALL later units, not only the first one (often a step-down).

    Negative requires full *in-hospital* time coverage through the horizon,
    no confirmed readmit, and no ambiguous alternative ICU unit transition.
    Otherwise label is NULL. Never compare time offsets across admissions.
    """
    groups = defaultdict(list)
    seen_ids = set()
    for r in all_icu.itertuples(index=False):
        sid = int(r.patientunitstayid)
        if sid in seen_ids:
            raise ValueError(f"Duplicate eICU unit ID {sid}: refuse readmission labels")
        seen_ids.add(sid)
        if pd.isna(r.ICU_ADMIT_FROM_HOSP_MIN) or not text(r.uniquepid):
            continue
        start = float(r.ICU_ADMIT_FROM_HOSP_MIN)
        if not math.isfinite(start):
            continue
        hospital_id = int(r.patienthealthsystemstayid)
        event = (start, sid, norm(getattr(r, "unitstaytype", "")),
                 text(getattr(r, "unittype", "")))
        groups[(text(r.uniquepid), hospital_id)].append(event)
    for seq in groups.values():
        seq.sort(key=lambda e: (e[0], e[1]))

    rows = []
    for r in tqdm(cohort.itertuples(index=False), total=len(cohort),
                  desc="eICU strict ICU readmission", unit="stays", dynamic_ncols=True,
                  disable=not progress):
        seq = groups.get((text(r.SUBJECT_ID), int(r.HADM_ID)), ())
        current_type = norm(getattr(r, "unitstaytype", ""))
        current_unit_type = text(getattr(r, "unittype", ""))
        discharge_location = text(getattr(r, "unitdischargelocation", ""))
        end_min = float(r.ICU_END_FROM_HOSP_MIN) if pd.notna(r.ICU_END_FROM_HOSP_MIN) else math.nan
        unit_end = float(r.UNIT_DISCHARGE_OFFSET) if pd.notna(r.UNIT_DISCHARGE_OFFSET) else math.nan
        hospital_offset = (float(r.HOSPITAL_DISCHARGE_OFFSET)
                           if pd.notna(r.HOSPITAL_DISCHARGE_OFFSET) else math.nan)
        remaining_h = ((hospital_offset - unit_end) / 60.0
                       if math.isfinite(hospital_offset) and math.isfinite(unit_end)
                       and hospital_offset >= unit_end else None)
        alive = pd.notna(r.IN_ICU_MORTALITY) and float(r.IN_ICU_MORTALITY) == 0.0
        source_ok = (current_type in {"admit", "readmit"}
                     and _is_icu_type(current_unit_type)
                     and not _direct_icu_transfer(discharge_location)
                     and math.isfinite(end_min)
                     and remaining_h is not None)
        eligible = bool(alive and source_ok)
        if not alive:
            audit['readmission_excluded_not_confirmed_alive'] += 1
        elif not source_ok:
            audit['readmission_excluded_invalid_index_or_hospital_interval'] += 1
            audit['readmission_excluded_index_type_' + (current_type or 'MISSING').replace('/', '_')] += 1

        confirmed = None
        uncertain_gaps = []
        ignored_types = Counter()
        if eligible:
            for start, sid, stay_type, dest_unit_type in seq:
                if sid == int(r.ICUSTAY_ID) or start < end_min:
                    continue
                gap = (start - end_min) / 60.0
                if gap < 0 or not math.isfinite(gap):
                    continue
                # An explicit source readmission plus an ICU-type unit is the
                # narrowest verifiable event. A zero-gap entry is equivocal.
                if (stay_type == READMIT_CONFIRMING_TYPE and _is_icu_type(dest_unit_type)
                    and gap > 0 and remaining_h is not None and gap <= remaining_h):
                    if confirmed is None or (gap, sid) < (confirmed[0], confirmed[1]):
                        confirmed = (gap, sid)
                elif stay_type == 'stepdown/other':
                    ignored_types['stepdown/other'] += 1
                else:
                    # transfer/admit/pre-admit, readmit for undo, empty or
                    # unknown state: not a proven ICU return, also not proof
                    # that no ICU re-entry occurred.
                    uncertain_gaps.append(gap)
                    ignored_types[stay_type or 'MISSING'] += 1
        for kind, count in ignored_types.items():
            audit['readmission_later_unit_' + kind.replace('/', '_').replace(' ', '_')] += count

        gap_h = confirmed[0] if confirmed is not None else None
        next_id = confirmed[1] if confirmed is not None else None
        obj = {"STAY": r.STAY, "ICUSTAY_ID": int(r.ICUSTAY_ID),
               "ELIGIBLE": int(eligible) if (pd.notna(r.IN_ICU_MORTALITY) and
                                         current_type in {"admit", "readmit"}) else "",
               "NEXT_ICUSTAY_ID": next_id if next_id is not None else "",
               "NEXT_HADM_ID": int(r.HADM_ID) if next_id is not None else "",
               "SAME_HADM_NEXT_ICU": 1 if next_id is not None else 0,
               "HOURS_TO_NEXT_ICU": round(gap_h, 4) if gap_h is not None else ""}
        if confirmed is not None:
            audit['readmission_confirmed_explicit_readmit_stays'] += 1
        for hours, name in WINDOWS:
            value = ""
            if eligible and gap_h is not None and 0 < gap_h <= hours:
                value = 1
            elif eligible and remaining_h is not None and remaining_h >= hours:
                if gap_h is None or gap_h > hours:
                    if not any(g <= hours for g in uncertain_gaps):
                        value = 0
            obj[f"READMISSION_{name}"] = value
            if value == 1:
                audit[f"readmission_{name}_positive_stays"] += 1
            elif value == 0:
                audit[f"readmission_{name}_negative_stays"] += 1
            else:
                audit[f"readmission_{name}_unknown_stays"] += 1
            if value != "":
                audit[f"readmission_{name}_labeled_stays"] += 1
        rows.append(obj)
    columns = ["STAY", "ICUSTAY_ID", "ELIGIBLE", "NEXT_ICUSTAY_ID",
               "NEXT_HADM_ID", "SAME_HADM_NEXT_ICU", "HOURS_TO_NEXT_ICU",
               *[f"READMISSION_{nm}" for _, nm in WINDOWS]]
    pd.DataFrame(rows, columns=columns).to_csv(labels / "icu_readmission.csv", index=False)
    audit['readmission_policy_explicit_readmit'] = len(cohort)
    print("    eICU strict readmission: " + ", ".join(
        f"{n}: +{audit[f'readmission_{n}_positive_stays']:,} "
        f"-{audit[f'readmission_{n}_negative_stays']:,} "
        f"?{audit[f'readmission_{n}_unknown_stays']:,}"
        for _, n in WINDOWS), flush=True)


def source_unit(raw_source: str, recipe: dict, *, table: str, field_name: str) -> str:
    """Only use units explicitly represented in the field name or official vital schema."""
    if table == "vitalperiodic":
        return VITAL_FIELD_UNIT.get(field_name.casefold(), "")
    if table == "nursecharting" and norm(raw_source) in NURSE_FIELD_UNIT:
        return NURSE_FIELD_UNIT[norm(raw_source)]
    m = re.findall(r"\(([^()]*)\)", raw_source)
    if m:
        hint = m[-1].strip()
        valid = {str(recipe.get("standard_unit", "")).casefold()}
        valid.update(str(k).casefold() for k in (recipe.get("unit_conversions") or {}))
        if hint.casefold() in valid: return hint
    return ""


def observations(raw_dir: Path, cohort: pd.DataFrame, mapping: dict, recipes: dict,
                 sink, first_hour: dict, audit: Counter, size: int,
                 progress: bool) -> None:
    cohort_by_sid = {int(r.ICUSTAY_ID): (r.STAY, float(r.UNIT_DISCHARGE_OFFSET))
                     for r in cohort.itertuples(index=False)}
    valid_stays = set(cohort_by_sid)
    for table in INPUT_TABLES:
        target = mapping.get(table)
        if not target: continue
        path = find_source(raw_dir, SOURCE_NAME[table])
        offset_col = SOURCE_OFFSETS[table]
        raw_count, written = 0, sink.total
        linked, clean = set(), set()
        metrics = {"total_samples": len(cohort), "linked_samples": 0, "clean_samples": 0, "kept_events": 0}
        if table == "lab":
            required, optional = ("patientunitstayid", offset_col, "labname"), (
                "labresult", "labresulttext", "labmeasurenamesystem", "labmeasurenameinterface")
        elif table == "nursecharting":
            required, optional = ("patientunitstayid", offset_col, "nursingchartvalue"), (
                "nursingchartcelltypevallabel", "nursingchartcelltypevalname")
            if not any(k in colnames(path) for k in optional):
                raise ValueError(f"{path.name}: no nurse chart label/name field")
        elif table == "respiratorycharting":
            required, optional = ("patientunitstayid", offset_col, "respchartvaluelabel", "respchartvalue"), ()
        else:
            required, optional = ("patientunitstayid", offset_col), tuple(target)
        for chunk in scan(path, required, optional, size=size, progress=progress, metrics=metrics):
            raw_count += len(chunk)
            chunk["patientunitstayid"] = pd.to_numeric(chunk.patientunitstayid, errors="coerce")
            chunk = chunk[chunk.patientunitstayid.isin(valid_stays)].copy()
            if chunk.empty: continue
            linked.update(chunk.patientunitstayid.dropna().astype(int).tolist())
            metrics["linked_samples"] = len(linked)
            chunk[offset_col] = pd.to_numeric(chunk[offset_col], errors="coerce")
            chunk["_unit_end"] = chunk.patientunitstayid.map(
                {sid: v[1] for sid, v in cohort_by_sid.items()})
            chunk = chunk[chunk[offset_col].ge(0) &
                          chunk[offset_col].le(chunk._unit_end)].copy()
            if chunk.empty: continue
            if table == "lab":
                chunk = chunk[chunk.labname.fillna("").map(norm).isin(target)]
            elif table == "nursecharting":
                label_hit = chunk.nursingchartcelltypevallabel.fillna("").map(norm).isin(target) \
                    if "nursingchartcelltypevallabel" in chunk else False
                name_hit = chunk.nursingchartcelltypevalname.fillna("").map(norm).isin(target) \
                    if "nursingchartcelltypevalname" in chunk else False
                chunk = chunk[label_hit | name_hit]
            elif table == "respiratorycharting":
                chunk = chunk[chunk.respchartvaluelabel.fillna("").map(norm).isin(target)]
            else:
                present = [k for k in target if k in chunk]
                if not present: continue
                chunk = chunk[chunk[present].notna().any(axis=1)]
            if chunk.empty: continue
            buf = []
            for r in chunk.itertuples(index=False):
                sid = int(r.patientunitstayid)
                if table == "lab":
                    sources = [(text(getattr(r,"labname", "")), text(getattr(r,"labresult", "")) or
                                text(getattr(r,"labresulttext", "")),
                                text(getattr(r,"labmeasurenamesystem", "")) or
                                text(getattr(r,"labmeasurenameinterface", "")))]
                elif table == "nursecharting":
                    sources = []
                    for key in ("nursingchartcelltypevallabel", "nursingchartcelltypevalname"):
                        nm = text(getattr(r,key, ""))
                        if nm and nm not in [s[0] for s in sources]:
                            sources.append((nm,text(getattr(r,"nursingchartvalue", "")), ""))
                elif table == "respiratorycharting":
                    sources = [(text(getattr(r,"respchartvaluelabel", "")),
                                text(getattr(r,"respchartvalue", "")), "")]
                else:
                    sources = [(field, text(getattr(r, field, "")), "") for field in target]
                minute = numeric(getattr(r, offset_col))
                if minute is None or minute < 0:
                    continue
                stay, end_offset = cohort_by_sid[sid]
                if minute > end_offset: continue
                for nm, rawval, unit in sources:
                    canonical = target.get(norm(nm))
                    if canonical is None: continue
                    cfg = recipes[canonical]
                    if not unit:unit=source_unit(nm,cfg,table=table,field_name=nm)
                    cls = common.classify_observation(rawval,None,unit,cfg)
                    if cls is None:
                        audit["observation_invalid_value_or_unit"] += 1
                        continue
                    value,std_unit=cls
                    hours=minute/60
                    buf.append({"STAY":stay,"HOURS":hours,"NAME":canonical,
                                "FEATURE_TYPE":cfg["feature_type"],"VALUE":value,
                                "STANDARD_UNIT":std_unit,"SOURCE_TABLE":SOURCE_NAME[table],
                                "SOURCE_ID":nm})
                    first_hour[stay]=min(first_hour.get(stay,math.inf),hours)
                    clean.add(stay)
            if buf:sink.write(buf)
            metrics["clean_samples"] = len(clean)
            metrics["kept_events"] = sink.total - written
        audit[f"{table}_raw_rows"] = raw_count
        audit[f"{table}_clean_icu_stays"] = len(clean)
        audit[f"{table}_written_events"] = sink.total - written
        print(f"    {SOURCE_NAME[table]}: scanned {raw_count:,} rows; written {sink.total-written:,} events; {len(clean):,} stays",flush=True)


def medications(raw_dir: Path, cohort: pd.DataFrame, mapping: dict, med_cfg,
                sink, first_hour: dict, audit: Counter, size: int,
                progress: bool) -> None:
    path = find_source(raw_dir, "infusionDrug")
    valid = dict(zip(cohort.ICUSTAY_ID.astype(int),zip(cohort.STAY,cohort.UNIT_DISCHARGE_OFFSET)))
    kept, linked, raw_rows, initial = set(), set(), 0, sink.total
    pending = []
    metrics = {"total_samples":len(cohort),"linked_samples":0,"clean_samples":0,"kept_events":0}
    for chunk in scan(path,("patientunitstayid","infusionoffset","drugname"),
                      ("drugrate","infusionrate","drugamount","volumeoffluid"),
                      size=size,progress=progress,metrics=metrics):
        raw_rows += len(chunk)
        for row in chunk.itertuples(index=False):
            sid= numeric(row.patientunitstayid)
            minute=numeric(row.infusionoffset)
            if sid is None or minute is None or int(sid) not in valid:continue
            stay,unit_end=valid[int(sid)]
            linked.add(stay)
            if minute<0 or minute>float(unit_end):continue
            name=medication_name(row.drugname,mapping)
            if name is None:continue
            event=row._asdict()
            classified=med_cfg.classify_medication_event("eICU","INFUSIONDRUG",event)
            action=classified.get("action")
            if classified.get("standard_name")!=name or action not in {"KEEP_VALUE","KEEP_NAME_ONLY"}:
                audit["infusiondrug_unproven_or_unmapped"]+=1
                continue
            h=float(minute)/60
            pending.append({"STAY":stay,"HOURS":h,"NAME":name,"ACTION":action,
                         "VALUE":classified.get("value") if action=="KEEP_VALUE" else None,
                         "UNIT":classified.get("unit") if action=="KEEP_VALUE" else None,
                         "QUANTITY_TYPE":classified.get("quantity_type") if action=="KEEP_VALUE" else None,
                         "SOURCE_TABLE":"INFUSIONDRUG","SOURCE_ID":text(row.drugname),
                         "EVIDENCE":text(classified.get("reason"))})
            common._flush(sink,pending)
            audit[f"infusiondrug_{action}"]+=1
            kept.add(stay)
            first_hour[stay]=min(first_hour.get(stay,math.inf),h)
        metrics["linked_samples"]=len(linked)
        metrics["clean_samples"]=len(kept)
        metrics["kept_events"]=sink.total-initial+len(pending)
    sink.write(pending)
    audit["infusiondrug_raw_rows"]=raw_rows
    audit["infusiondrug_clean_stays"]=len(kept)
    print(f"    infusionDrug: scanned {raw_rows:,}; kept {sink.total-initial:,} events; stays {len(kept):,}",flush=True)


def prescriptions(raw_dir: Path, cohort:pd.DataFrame, mapping:dict, labels:Path,
                  sink,audit:Counter,size:int,progress:bool)->list[str]:
    names=sorted(set(mapping.values()))
    name_index={v:i for i,v in enumerate(names)}
    stays={int(sid):(i, float(duration)) for i,(sid,duration) in enumerate(
        zip(cohort.ICUSTAY_ID,cohort.UNIT_DISCHARGE_OFFSET))}
    dense=np.zeros((len(cohort),len(names)),dtype=np.uint8)
    path=find_source(raw_dir,"medication")
    linked,covered=set(),set()
    audit["prescription_label_concepts"]=len(names)
    metrics={"total_samples":len(cohort),"linked_samples":0,"clean_samples":0,"kept_events":0}
    raw_n=0
    for chunk in scan(path,("patientunitstayid","drugname","drugorderoffset"),
                      ("drughiclseqno","drugordercancelled","drugstartoffset"),
                      size=size,progress=progress,metrics=metrics):
        raw_n+=len(chunk)
        buf=[]
        for row in chunk.itertuples(index=False):
            sid=numeric(row.patientunitstayid)
            offset=numeric(row.drugorderoffset)
            if sid is None or int(sid) not in stays or offset is None:continue
            idx,max_off=stays[int(sid)]
            linked.add(int(sid))
            if offset<0 or offset>max_off:continue
            canceled=norm(getattr(row,"drugordercancelled",""))
            if canceled in {"yes","y","true","1","cancelled","canceled"}:
                audit["medication_cancelled_orders"]+=1
                continue
            name=medication_name(row.drugname,mapping,getattr(row,"drughiclseqno",""))
            if name is None:continue
            dense[idx,name_index[name]]=1
            covered.add(int(sid))
            buf.append({"STAY":cohort.iloc[idx].STAY,"NAME":name,
                        "SOURCE_TABLE":"MEDICATION",
                        "HICL":text(getattr(row,"drughiclseqno","")),
                        "DRUG_NAME":text(row.drugname),
                        "DRUG_ORDER_HOURS":float(offset/60),
                        "TIME_PRECISION":"minute_offset_from_icu_admit"})
        if buf:sink.write(buf)
        metrics["linked_samples"]=len(linked)
        metrics["clean_samples"]=len(covered)
        metrics["kept_events"]=sink.total
    frame=pd.DataFrame(dense,columns=names)
    frame.insert(0,"STAY",cohort.STAY.values)
    frame.to_csv(labels/"medication_prescription_binary.csv",index=False)
    audit["medication_raw_rows"]=raw_n
    audit["prescription_positive_stay_medication_pairs"]=int(dense.sum())
    audit["prescription_stays_with_positives"]=len(covered)
    print(f"    medication orders: {raw_n:,} rows; classes={len(names)}, positive stay-medication pairs={int(dense.sum()):,}",flush=True)
    return names


def temporal(cohort:pd.DataFrame,first_hour:dict,labels:Path,los_sink,decomp_sink,
             audit:Counter,sample_rate:float,progress:bool)->None:
    mort,losbuf,decb,los_stays=[],[],[],0
    if sample_rate<=0:raise ValueError("sample_rate must be positive")
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),
                  desc="Mortality / LOS ICU stays",unit="stays",dynamic_ncols=True,
                  disable=not progress):
        first=first_hour.get(r.STAY,math.inf)
        if r.LOS_HOURS>=48 and first<=48:
            mort.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":48.0,
                         "Y_TRUE":float(r.IN_HOSPITAL_MORTALITY) if pd.notna(r.IN_HOSPITAL_MORTALITY) else None})
        if not math.isfinite(first):
            audit["stays_without_input_events"]+=1
            continue
        los_stays+=1
        for hour in np.arange(0.,float(r.LOS_HOURS),sample_rate):
            if hour<=common.MIN_PREDICTION_HOURS or hour<=first:continue
            hour=float(round(hour,4))
            losbuf.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":hour,
                           "Y_TRUE":float(round(r.LOS_HOURS-hour,4))})
            decb.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":hour,"Y_TRUE":None})
            common._flush(los_sink,losbuf)
            common._flush(decomp_sink,decb)
    los_sink.write(losbuf);decomp_sink.write(decb)
    pd.DataFrame(mort,columns=["STAY","PERIOD_LENGTH_HOURS","Y_TRUE"]).to_csv(
        labels/"mortality_48h.csv",index=False)
    audit["mortality_48h_samples"]=len(mort)
    audit["mortality_48h_labeled"]=sum(x["Y_TRUE"] is not None for x in mort)
    audit["los_labeled_stays"]=los_stays
    audit["los_temporal_samples"]=los_sink.total
    audit["decomp_temporal_samples_total"]=decomp_sink.total
    audit["decomp_temporal_labeled"]=0
    audit["decomp_temporal_missing"]=decomp_sink.total


def save_static(cohort:pd.DataFrame,inputs:Path,auditdir:Path):
    cohort[["STAY","AGE","GENDER","RACE_ETHNICITY","ADMISSION_TYPE",
            "ICU_TYPE","PRIOR_ICU_STAYS"]].to_csv(inputs/"static.csv",index=False)
    cohort[["STAY","SUBJECT_ID","HADM_ID","ICUSTAY_ID","LOS_HOURS",
            "HOSPITAL_ADMIT_OFFSET","HOSPITAL_DISCHARGE_OFFSET",
            "UNIT_DISCHARGE_OFFSET","IN_ICU_MORTALITY","IN_HOSPITAL_MORTALITY",
            "HOSPITAL_ID","UNIT_VISIT_NUMBER","UNIT_STAY_TYPE"]].to_csv(
                auditdir/"cohort_metadata_NOT_INPUT.csv",index=False)


def validate(raw_dir:Path,mapping_dir:Path):
    for name in ("patient","diagnosis","lab","nurseCharting","respiratoryCharting",
                 "vitalPeriodic","infusionDrug","medication"):
        find_source(raw_dir,name)
    for f in ("Mapping_observation.csv","Mapping_medication.csv",
              "Mapping_medication_label.csv","Mapping_procedure.csv",
              "unified_feature_config.py","unified_medication_config.py",
              "procedure_config.py","core_disease_config_icd10.yaml"):
        common.required_file(mapping_dir,f)


def run(*,raw_dir:Path,mapping_dir:Path,output_dir:Path,seed:int=42,
        train_ratio:float=.8,split_unit:str="stay",chunk_size:int=300_000,
        sample_rate:float=1.0,force:bool=False,progress:bool=True)->None:
    raw_dir,mapping_dir,output_dir=map(Path,(raw_dir,mapping_dir,output_dir))
    validate(raw_dir,mapping_dir)
    oc=common.load_module(mapping_dir/"unified_feature_config.py","harmoicu_eicu_obs")
    mc=common.load_module(mapping_dir/"unified_medication_config.py","harmoicu_eicu_med")
    pc=common.load_module(mapping_dir/"procedure_config.py","harmoicu_eicu_proc")
    recipes=oc.FEATURE_RECIPES
    obsmap=load_obs_mapping(mapping_dir/"Mapping_observation.csv")
    missing=sorted(set(x for mp in obsmap.values() for x in mp.values())-set(recipes))
    if missing:raise ValueError(f"eICU Observation names absent from unified feature Config: {missing}")
    medmap=load_med_mapping(mapping_dir/"Mapping_medication.csv","INFUSIONDRUG")
    rxmap=load_med_mapping(mapping_dir/"Mapping_medication_label.csv","MEDICATION")
    for (kind,sid),name in medmap.items():
        if mc.SOURCE_MAPPING.get(("EICU","INFUSIONDRUG",kind,sid))!=name:
            raise ValueError(f"Medication config/Mapping inconsistency: {kind}:{sid} -> {name}")
    procmap=pc.load_mapping(mapping_dir/"Mapping_procedure.csv")
    if any(db.upper()=="EICU" for db, sid in procmap):
        raise ValueError("eICU strict procedure Mapping has entries; source normalization must be implemented")
    if output_dir.exists() and not force:
        raise RuntimeError(f"Output already exists: {output_dir}. Use --force to replace it")
    tmp=output_dir.with_name(output_dir.name+"__INCOMPLETE")
    if tmp.exists():
        if not force:raise RuntimeError(f"Incomplete output: {tmp}; use --force to restart")
        shutil.rmtree(tmp)
    inp,lab,split,aud=(tmp/x for x in ("Input","Label","Split","Audit"))
    for folder in (inp,lab,split,aud):folder.mkdir(parents=True,exist_ok=True)
    sinks={
        "observation":common.ParquetSink(inp/"observations.parquet",common.INPUT_OBS_SCHEMA),
        "medication":common.ParquetSink(inp/"medications.parquet",common.INPUT_MED_SCHEMA),
        "procedure_event":common.ParquetSink(inp/"procedure_events.parquet",common.INPUT_PROC_SCHEMA),
        "procedure_continuous":common.ParquetSink(inp/"procedure_continuous.parquet",common.INPUT_PROC_SCHEMA),
        "prescription_source":common.ParquetSink(lab/"prescription_events.parquet",RX_SCHEMA),
        "los":common.ParquetSink(lab/"los_hourly.parquet",common.TEMPORAL_LABEL_SCHEMA),
        "decomp":common.ParquetSink(lab/"decompensation_hourly.parquet",common.TEMPORAL_LABEL_SCHEMA),
    }
    audit=Counter()
    try:
        print("\n[Stage 1/8] ICU stay cohort, age & six Static features",flush=True)
        cohort,all_icu=make_cohort(raw_dir,audit,progress)
        if cohort.empty:raise RuntimeError("No eligible eICU ICU stays")
        parts=common.make_split(cohort,seed=seed,ratio=train_ratio,unit=split_unit)
        parts.to_csv(split/"train_test.csv",index=False)
        for p in ("train","test"):
            parts[parts.PARTITION==p].to_csv(split/f"{p}_stays.csv",index=False)
        audit["train_stays"]=int(parts.PARTITION.eq("train").sum())
        audit["test_stays"]=int(parts.PARTITION.eq("test").sum())
        save_static(cohort,inp,aud)
        print("\n[Stage 2/8] eICU diagnosis ICD-9 phenotyping",flush=True)
        phenotype_names=phenotypes(raw_dir,mapping_dir,cohort,lab,chunk_size,audit,progress)
        print("\n[Stage 3/8] Same-hospital ICU readmission with censored unknowns",flush=True)
        readmission(cohort,all_icu,lab,audit,progress)
        print("\n[Stage 4/8] Harmonized Observation: lab/nurse/respiratory/vitals",flush=True)
        first_hour={}
        observations(raw_dir,cohort,obsmap,recipes,sinks["observation"],first_hour,audit,chunk_size,progress)
        print("\n[Stage 5/8] Strict actual drug infusions (NOT orders)",flush=True)
        medications(raw_dir,cohort,medmap,mc,sinks["medication"],first_hour,audit,chunk_size,progress)
        print("\n[Stage 6/8] Procedures: no approved eICU mapping, empty schemas",flush=True)
        audit["procedure_event_approved_ids"]=0
        audit["procedure_continuous_approved_ids"]=0
        print("\n[Stage 7/8] Medication order labels from MEDICATION table (NOT input)",flush=True)
        rx_names=prescriptions(raw_dir,cohort,rxmap,lab,sinks["prescription_source"],audit,chunk_size,progress)
        print("\n[Stage 8/8] Mortality 48h, hourly LOS; Decompensation unavailable",flush=True)
        temporal(cohort,first_hour,lab,sinks["los"],sinks["decomp"],audit,sample_rate,progress)
        for sink in sinks.values():sink.close()
        common.write_procedure_duration_summary(inp/"procedure_continuous.parquet",
                                                inp/"procedure_continuous_duration_by_stay.csv")
        summary={"database":"eICU","raw_dir":str(raw_dir),"mapping_dir":str(mapping_dir),
            "seed":seed,"split_unit":split_unit,"train_ratio":train_ratio,
            "sample_rate_hours":sample_rate,"chunk_size":chunk_size,
            "cohort_policy":"18 <= AGE < 150; legacy eICU >89 encoded as 90; one ICU unitstay per sample; do not exclude multiple stays per hospital admission",
            "time_axis":"Minute offsets relative to each ICU admission; ALL input hours are offset/60; no synthetic absolute timestamps",
            "history":"PRIOR_ICU_STAYS is within current hospital admission; cross-hospital prior count unobservable",
            "phenotyping":"ICD9 diagnosis.csv, YAML use_in_benchmark enabled",
            "mortality":"hospitalDischargeStatus alive/expired at 48h ICU landmark, otherwise NA; not an exact death time",
            "decompensation":"hourly rows unlabelled (NA) because exact death time unavailable",
            "readmission":"STRICT within-same-patientHealthSystemStayID: later unitStayType=readmit only, strictly after current ICU exit, valid ICU-type; transfer/stepdown and administrative records are not positives; negative needs complete in-hospital horizon and no ambiguous later unit; else NULL",
            "readmission_policy_version":READMISSION_RULE_VERSION,
            "medication_input":"strictly verified positive infusion rate in infusionDrug; mapped standard name, validated quantity or name only",
            "medication_label":"ordered medications from MEDICATION drugOrderOffset with cancelled orders dropped; NOT administered medication; Rx Parquet source ID is HICL, NOT NDC",
            "procedure":"no approved eICU procedures in strict 22-name mapping; files empty, not evidence of no procedures",
            "observation_coverage":"mapped eICU features from lab/nurseCharting/respiratoryCharting/vitalPeriodic only",
            "observations_concepts":len(set(v for m in obsmap.values() for v in m.values())),
            "phenotyping_concepts":len(phenotype_names),"prescription_label_concepts":len(rx_names),
            "parquet_rows":{name:s.total for name,s in sinks.items()},
            "counts":dict(sorted(audit.items()))}
        (aud/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        with (aud/"counts.csv").open("w",encoding="utf-8-sig",newline="") as f:
            wr=csv.writer(f);wr.writerow(["METRIC","COUNT"]);wr.writerows(sorted(audit.items()))
        (aud/"README.txt").write_text(
            "eICU-CRD Stage 1. Unit time = relative ICU hours. AGE >89 -> 90.\n"
            "Static: six fields, no outcome leakage. Individual stay is patientUnitStayID.\n"
            "Drug Input = strictly validated infusionDrug, not medication orders.\n"
            "Medication labels = medication orders, not actual administration.\n"
            "No approved eICU procedure mapping. Decompensation unavailable (NA).\n"
            "Readmission requires explicit later readmit; transfer/stepdown not events; censored cases NA.\n"
            "All outcome and hospital offsets only in Audit.\n",encoding="utf-8")
        if output_dir.exists():shutil.rmtree(output_dir)
        tmp.rename(output_dir)
        print(f"\n[DONE] eICU: {len(cohort):,} stays, train={audit['train_stays']:,}, "
              f"test={audit['test_stays']:,}; observation={sinks['observation'].total:,}, "
              f"infusions={sinks['medication'].total:,}, Rx pairs={audit['prescription_positive_stay_medication_pairs']:,}\n"
              f"[DONE] Output: {output_dir}",flush=True)
    except Exception:
        for sink in sinks.values():
            try:sink.close()
            except Exception:pass
        print(f"[FAILED] Partial output: {tmp} (use --force to clear)",flush=True)
        raise

if __name__=="__main__":
    raise SystemExit("Use python run_stage1.py --db eICU from HarmoICU root")
