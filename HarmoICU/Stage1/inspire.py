#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage 1 -- INSPIRE perioperative research dataset (OMOP-independent).

Designed for the INSPIRE CSV release and FINAL eight-database Mapping/Config:
    Mapping_observation.csv, unified_feature_config.py,
    Mapping_medication.csv, unified_medication_config.py,
    Mapping_medication_label.csv, Mapping_procedure.csv,
    core_disease_config_icd10.yaml.

IMPORTANT:
  * INSPIRE's op_id identifies SURGERY, NOT an ICU stay. ICU sample identity is
    unique (subject_id, hadm_id, icuin_time, icuout_time); multiple operations
    referring to the same ICU interval are deduplicated. Distinct ICU intervals
    for the same admission are retained. The source op_id representing each
    ICU interval is stored in AUDIT metadata, not used as a generic stay ID.
  * INSPIRE times are deidentified minutes relative to a common subject timeline,
    NOT conventional datetimes. All event hours are relative to ICU admission.
  * Intraoperative vitals are not treated as ICU records unless their actual
    chart_time falls inside a verified ICU interval.
  * Input features are separate from outcomes and prescription labels.
  * ICU readmission: verified positives only; a missing future surgery-linked ICU
    record is NOT evidence of a negative readmission (INSPIRE ICU ascertainment
    is limited to 24h-post-surgery admissions). No hospital readmission label.
  * The actual administered-medications table is an INPUT. There is no approved
    INSPIRE source in Mapping_medication_label.csv, so prescription binary
    targets are NULL, not all-zero.
  * No INSPIRE source IDs are approved in strict Mapping_procedure.csv; do not
    turn surgery/ICD10-PCS into an ICU procedure without approved mapping.
  * Missing AGE -> reject; other unavailable static variables -> UNKNOWN / NA.
  * 48h mortality and 24h decomp use actual relative inhosp_death_time when
    available; no fabricated death timestamps.

The import of .mimic3 only reuses writer/schema/helper functions; no MIMIC-III
raw data are read.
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

FILE_NAMES = ("operations", "diagnosis", "parameters", "labs", "vitals", "ward_vitals", "medications")
OBS_TABLES = ("labs", "vitals", "ward_vitals")
READMISSION_WINDOWS = ((48., "48h"), (168., "7d"), (336., "14d"), (720., "30d"))
RX_SCHEMA = common.RX_SCHEMA


def token(x: Any) -> str:
    if x is None or pd.isna(x):
        return ""
    return str(x).strip()


def norm(x: Any) -> str:
    return " ".join(token(x).casefold().split())


def sid(x: Any) -> str:
    s = token(x)
    if not s or s.casefold() in {"null", "none", "nan", "na"}:
        return ""
    if re.fullmatch(r"[+-]?\d+\.0+", s):
        return s.split(".")[0]
    return s


def num(x: Any) -> float:
    try:
        z = float(str(x).strip().replace(",", ""))
        return z if math.isfinite(z) else math.nan
    except (TypeError, ValueError, OverflowError):
        return math.nan


def source(raw_dir: Path, name: str, required: bool = True) -> Path | None:
    dirs = [raw_dir, raw_dir / "data", raw_dir / "inspire", raw_dir / "INSPIRE"]
    for folder in dirs:
        if not folder.is_dir():
            continue
        files = {p.name.casefold(): p for p in folder.iterdir() if p.is_file()}
        for ext in (".csv", ".csv.gz"):
            found = files.get((name + ext).casefold())
            if found is not None:
                return found
    if required:
        raise FileNotFoundError(f"INSPIRE raw table {name}.csv[.gz] not found under {raw_dir}")
    return None


def header(path: Path) -> dict[str, str]:
    return {str(c).strip().casefold(): str(c) for c in pd.read_csv(path, nrows=0).columns}


def read_small(path: Path, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> pd.DataFrame:
    h = header(path)
    missing = [c for c in required if c.casefold() not in h]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}; available: {list(h)}")
    cols = list(dict.fromkeys(h[c.casefold()] for c in (*required, *optional) if c.casefold() in h))
    df = pd.read_csv(path, usecols=cols, dtype=str, low_memory=False)
    df.columns = [c.strip().casefold() for c in df.columns]
    return df


def chunks(path: Path, required: tuple[str, ...], optional: tuple[str, ...],
           chunk_size: int, progress: bool, metrics: dict | None = None):
    h = header(path)
    missing = [c for c in required if c.casefold() not in h]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}; available: {list(h)}")
    cols = list(dict.fromkeys(h[c.casefold()] for c in (*required, *optional) if c.casefold() in h))
    for part in common._chunk_read(path, size=chunk_size, dtype=str, usecols=cols,
                                    progress_label=path.name, progress=progress,
                                    sample_metrics=metrics):
        part.columns = [c.strip().casefold() for c in part.columns]
        yield part


def times_minutes(series: pd.Series, name: str) -> pd.Series:
    """INSPIRE's deidentified time offsets are numeric MINUTES, not UNIX dates.

    Unlike legacy scripts, reject nonnumeric values rather than silently
    interpolating invalid mixtures as absolute datetimes.
    """
    s = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & series.astype(str).str.strip().ne("") & s.isna()
    if invalid.any():
        raise ValueError(f"INSPIRE {name}: {int(invalid.sum())} nonnumeric time offsets; "
                         "expected relative minutes. Check dataset version/schema.")
    return s.astype(float)


def make_cohort(raw_dir: Path, audit: Counter, progress: bool):
    path = source(raw_dir, "operations")
    df = read_small(path, ("subject_id", "hadm_id", "op_id", "age", "sex",
                           "icuin_time", "icuout_time"),
                    ("admission_time", "discharge_time", "inhosp_death_time",
                     "allcause_death_time", "opstart_time", "opend_time", "emop"))
    audit["operations_raw_rows"] = len(df)
    for col in ("subject_id", "hadm_id", "op_id"):
        df[col] = df[col].map(sid)
    df = df[(df.subject_id != "") & (df.hadm_id != "") & (df.op_id != "")].copy()
    for col in ("icuin_time", "icuout_time", "admission_time", "discharge_time",
                "inhosp_death_time", "allcause_death_time", "opstart_time", "opend_time"):
        if col not in df:
            df[col] = np.nan
        df[col] = times_minutes(df[col], col)
    df["age"] = pd.to_numeric(df.age, errors="coerce")
    df["age"] = df.age.where(np.isfinite(df.age))
    # No conversion of anonymized/binned age; preserve source age policy.
    df = df[df.icuin_time.notna() & df.icuout_time.notna() &
            (df.icuout_time > df.icuin_time)].copy()
    audit["operations_with_icu_interval"] = len(df)
    # Multiple surgeries may point to the very same ICU stay; op_id is NOT stay_id.
    group_keys = ["subject_id", "hadm_id", "icuin_time", "icuout_time"]
    df = df.sort_values(["subject_id", "hadm_id", "icuin_time", "icuout_time", "op_id"])
    all_stays_rows = []
    duplicates = 0
    for key, g in tqdm(df.groupby(group_keys, sort=False), total=df.groupby(group_keys).ngroups,
                       desc="INSPIRE distinct ICU intervals", unit="stays", dynamic_ncols=True,
                       disable=not progress):
        r = g.iloc[0]
        duplicates += len(g) - 1
        # Stable source-based integer-derived identifier, representative first operation.
        # Conflict across ICU intervals is handled below using deterministic suffix.
        opid = min((sid(x) for x in g.op_id), key=lambda z: (len(z), z))
        age = g.age.dropna()
        death = g.inhosp_death_time.dropna()
        admission = g.admission_time.dropna()
        discharge = g.discharge_time.dropna()
        all_stays_rows.append({
            "SUBJECT_ID": key[0], "HADM_ID": key[1], "SOURCE_OP_ID": opid,
            "SOURCE_OP_IDS": "|".join(sorted(set(g.op_id))),
            "INTIME_MIN": float(key[2]), "OUTTIME_MIN": float(key[3]),
            "ADMITTIME_MIN": float(admission.min()) if len(admission) else math.nan,
            "DISCHTIME_MIN": float(discharge.max()) if len(discharge) else math.nan,
            "DEATHTIME_MIN": float(death.min()) if len(death) else math.nan,
            "AGE": float(age.iloc[0]) if len(age) else math.nan,
            "GENDER_RAW": token(r.sex),
            "OPERATIONS_FOR_ICU": len(g),
        })
    all_icu = pd.DataFrame(all_stays_rows)
    if all_icu.empty:
        raise RuntimeError("No INSPIRE ICU admissions with both icuin_time and icuout_time")
    # Deterministic distinct stay key: all intervals of one representative op_id
    # are disambiguated. Never use op_id alone as a patientunitstayid.
    all_icu = all_icu.sort_values(["SUBJECT_ID", "INTIME_MIN", "OUTTIME_MIN", "SOURCE_OP_ID"]).reset_index(drop=True)
    all_icu["ICUSTAY_ID"] = [f"{sid(op)}__{i}" for i, op in enumerate(all_icu.SOURCE_OP_ID)]
    # Prefer single numeric-like op_id if globally unique, otherwise the suffix is necessary.
    all_icu["STAY"] = "INSPIRE_" + all_icu["ICUSTAY_ID"].astype(str)
    all_icu["LOS_HOURS"] = (all_icu.OUTTIME_MIN - all_icu.INTIME_MIN) / 60.
    all_icu["IN_HOSPITAL_MORTALITY"] = all_icu.DEATHTIME_MIN.notna().astype(int)
    all_icu["IN_ICU_MORTALITY"] = (
        all_icu.DEATHTIME_MIN.notna() &
        (all_icu.DEATHTIME_MIN >= all_icu.INTIME_MIN) &
        (all_icu.DEATHTIME_MIN <= all_icu.OUTTIME_MIN)
    ).astype(int)
    # Treat in-database prior ICU intervals as a lower bound; do not assert complete history.
    all_icu["PRIOR_ICU_STAYS"] = 0
    for _, group in all_icu.groupby("SUBJECT_ID", sort=False):
        order = group.sort_values("INTIME_MIN")
        starts = order.INTIME_MIN.to_numpy()
        all_icu.loc[order.index, "PRIOR_ICU_STAYS"] = [int(np.sum(starts < t)) for t in starts]
    cohort = all_icu[(all_icu.AGE >= 18) & (all_icu.AGE < 150)].copy()
    audit["excluded_age"] = len(all_icu) - len(cohort)
    audit["duplicate_surgical_rows_same_icu"] = duplicates
    cohort["GENDER"] = cohort.GENDER_RAW.map(
        lambda v: "MALE" if norm(v) in {"m", "male"} else (
            "FEMALE" if norm(v) in {"f", "female"} else "UNKNOWN"))
    cohort["RACE_ETHNICITY"] = "UNKNOWN"
    cohort["ICU_TYPE"] = "UNKNOWN"   # INSPIRE doesn't expose standardized ICU department
    cohort["ADMISSION_TYPE"] = "UNKNOWN"  # EMOP is emergency surgery, NOT admission type
    audit["eligible_icustays"] = len(cohort)
    audit["eligible_subjects"] = cohort.SUBJECT_ID.nunique()
    print(f"    Distinct ICU intervals: {len(all_icu):,}; eligible adult ICU stays: {len(cohort):,}; "
          f"duplicates collapsed: {duplicates:,}", flush=True)
    return cohort, all_icu


def load_observation_mapping(mapping_dir: Path, params_path: Path, recipes: dict):
    m = pd.read_csv(mapping_dir / "Mapping_observation.csv", dtype=str).fillna("")
    if not {"UMLS_Name", "INSPIRE_IDs"}.issubset(m):
        raise ValueError("Mapping_observation.csv missing UMLS_Name / INSPIRE_IDs")
    p = read_small(params_path, ("table", "label", "unit", "description"))
    ref: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for row in p.itertuples(index=False):
        t = norm(row.table); d = norm(row.description)
        if t and d and token(row.label):
            ref[(t, d)].add((token(row.label), token(row.unit)))
    result: dict[str, dict[str, list[tuple[str, str, str]]]] = defaultdict(lambda: defaultdict(list))
    unmatched=[]
    for r in m.itertuples(index=False):
        name = token(r.UMLS_Name)
        if name not in recipes:  # final recipe is authoritative
            continue
        for item in token(r.INSPIRE_IDs).split("|"):
            item=item.strip()
            if not item or ":" not in item:
                continue
            tab, desc = item.split(":",1)
            key = (norm(tab),norm(desc))
            found=ref.get(key,set())
            if len(found)!=1:
                unmatched.append({"NAME":name,"SOURCE_IDENTIFIER":item,
                                  "REASON":"no parameter reference" if not found else "ambiguous parameter reference"})
                continue
            label, unit = next(iter(found))
            triplet=(name, unit, desc)
            if triplet not in result[norm(tab)][norm(label)]:
                result[norm(tab)][norm(label)].append(triplet)
    return result, unmatched


def load_medication_mapping(path: Path) -> dict[str,str]:
    df = pd.read_csv(path,dtype=str).fillna("")
    needed={"STANDARD_NAME","INSPIRE_SOURCE_IDENTIFIERS"}
    if not needed.issubset(df):
        raise ValueError(f"{path.name} missing {sorted(needed-set(df))}")
    out={}
    for row in df.itertuples(index=False):
        name=token(row.STANDARD_NAME)
        for entry in json.loads(row.INSPIRE_SOURCE_IDENTIFIERS or "[]"):
            if token(entry.get("source_table")).upper()!="MEDICATIONS":
                continue
            key=norm(entry.get("source_id"))
            if key in out and out[key]!=name:
                raise ValueError(f"INSPIRE medication identifier {key!r} maps to {out[key]} and {name}")
            out[key]=name
    return out


def validate_medications_against_config(medmap: dict[str,str], medcfg):
    conf=getattr(medcfg,"SOURCE_MAPPING",{})
    if not isinstance(conf,dict):
        raise ValueError("unified_medication_config.py must export SOURCE_MAPPING")
    missing=[]
    for drug,nm in medmap.items():
        key=("INSPIRE","MEDICATIONS","ORIGINAL_NAME",drug)
        if conf.get(key)!=nm:
            missing.append((drug,nm,conf.get(key)))
    if missing:
        raise ValueError(f"INSPIRE Mapping_medication vs Config mismatch: {missing[:10]}")


def assign_to_cohort(df:pd.DataFrame, cohort:pd.DataFrame, *, source_has_op:bool,
                     audit:Counter)->pd.DataFrame:
    """Only unambiguous event-to-ICU assignments, no cross-stay duplication."""
    if df.empty:
        return df
    df=df.copy()
    df["subject_id"] = df.subject_id.map(sid)
    df["chart_min"] = pd.to_numeric(df.chart_time,errors="coerce")
    df=df[(df.subject_id!="") & df.chart_min.notna()].copy()
    if df.empty:return df
    if source_has_op and "op_id" in df:
        df["op_id"] = df.op_id.map(sid)
        op_rows=[]
        for r in cohort.itertuples(index=False):
            op_rows.extend((r.SUBJECT_ID, op, r.STAY, r.INTIME_MIN, r.OUTTIME_MIN)
                           for op in str(r.SOURCE_OP_IDS).split("|") if op)
        opmap=pd.DataFrame(op_rows,columns=["subject_id","op_id","STAY","INTIME_MIN","OUTTIME_MIN"])
        df=df.merge(opmap,on=["subject_id","op_id"],how="inner")
    else:
        df=df.merge(cohort[["SUBJECT_ID","STAY","INTIME_MIN","OUTTIME_MIN"]].rename(
                    columns={"SUBJECT_ID":"subject_id"}),on="subject_id",how="inner")
    df=df[(df.chart_min >= df.INTIME_MIN) & (df.chart_min <= df.OUTTIME_MIN)].copy()
    if df.empty:return df
    # Any source row matching multiple ICU intervals is ambiguous, including
    # an op_id repeated across different source rows/windows. Reject it.
    counts=df.groupby("_raw_row_id")["STAY"].transform("nunique")
    audit["ambiguous_event_assignments_rejected"]+=int((counts>1).sum())
    df=df[counts==1]
    df["HOURS"]=(df.chart_min-df.INTIME_MIN)/60.
    return df[(df.HOURS>=0)&np.isfinite(df.HOURS)]


def observations(raw_dir: Path, cohort: pd.DataFrame, mapping: dict,
                 recipes: dict, sink: common.ParquetSink, first_hour: dict,
                 audit: Counter, chunk_size: int, progress:bool):
    linked=set(); cleaned=set(); buffer=[]
    for tab in OBS_TABLES:
        targets=mapping.get(tab,{})
        if not targets:
            print(f"    {tab}: no approved mapping, skipped",flush=True)
            continue
        path=source(raw_dir,tab,required=False)
        if path is None:
            print(f"    [WARN] {tab}.csv absent; skipped",flush=True)
            continue
        has_op = tab=="vitals" and "op_id" in header(path)
        metrics={"total_samples":len(cohort),"linked_samples":0,"clean_samples":0}
        scans=0
        for chunk in chunks(path,("subject_id","chart_time","item_name","value"),
                            ("op_id",) if has_op else (),chunk_size,progress,metrics):
            scans+=len(chunk)
            chunk=chunk[chunk.item_name.map(norm).isin(targets)].copy()
            if chunk.empty:continue
            chunk["_raw_row_id"]=np.arange(len(chunk),dtype=np.int64)
            # Cannot use patient/time alone for 'vitals' from an OR operation; match op_id.
            assigned=assign_to_cohort(chunk,cohort,source_has_op=has_op,audit=audit)
            if assigned.empty:continue
            linked.update(assigned.STAY.unique());metrics["linked_samples"]=len(linked)
            for item, group in assigned.groupby(assigned.item_name.map(norm),sort=False):
                for name,unit,_desc in targets[item]:
                    recipe=recipes[name]
                    for r in group.itertuples(index=False):
                        # INSPIRE chart table values don't carry units; parameters.csv does.
                        cleaned_result=common.classify_observation(r.value,r.value,unit,recipe)
                        if cleaned_result is None:
                            audit["observations_rejected_by_recipe"]+=1
                            continue
                        val,std_unit=cleaned_result
                        stay=r.STAY;h=float(r.HOURS)
                        buffer.append({"STAY":stay,"HOURS":h,"NAME":name,
                                       "FEATURE_TYPE":recipe.get("feature_type",""),
                                       "VALUE":float(val),"STANDARD_UNIT":std_unit,
                                       "SOURCE_TABLE":tab.upper(),"SOURCE_ID":token(r.item_name)})
                        cleaned.add(stay);first_hour[stay]=min(first_hour.get(stay,math.inf),h)
                        common._flush(sink,buffer)
            metrics["clean_samples"]=len(cleaned)
        audit[f"{tab}_raw_rows_scanned"]=scans
        print(f"    {tab}: linked {len(linked):,}, clean {len(cleaned):,} ICU stays",flush=True)
    sink.write(buffer)
    audit["observation_clean_stays"]=len(cleaned)


def medication_inputs(raw_dir:Path,cohort:pd.DataFrame,medmap:dict,medcfg,
                      sink:common.ParquetSink,first_hour:dict,audit:Counter,
                      chunk_size:int,progress:bool):
    path=source(raw_dir,"medications",required=False)
    if path is None:
        print("    [WARN] INSPIRE medications.csv unavailable",flush=True)
        return
    linked=set();kept=set();buf=[];nraw=0
    metrics={"total_samples":len(cohort),"linked_samples":0,"clean_samples":0}
    opt=("op_id","route","dose","dose_unit","source_type","drug_name2","drug_name3")
    for chunk in chunks(path,("subject_id","chart_time","drug_name"),opt,
                        chunk_size,progress,metrics):
        nraw+=len(chunk)
        chunk["drug_name"]=chunk.drug_name.fillna("").astype(str).str.strip()
        chunk=chunk[chunk.drug_name.map(norm).isin(medmap)].copy()
        if chunk.empty:continue
        if "source_type" in chunk:
            chunk=chunk[chunk.source_type.map(norm).isin({"administration","administered","given"})]
        if chunk.empty:continue
        chunk["_raw_row_id"]=np.arange(len(chunk),dtype=np.int64)
        assigned=assign_to_cohort(chunk,cohort,source_has_op=False,audit=audit)
        if assigned.empty:continue
        linked.update(assigned.STAY.unique());metrics["linked_samples"]=len(linked)
        for row in assigned.to_dict("records"):
            classification=medcfg.classify_medication_event("INSPIRE","MEDICATIONS",row)
            if classification.get("action") not in {"KEEP_VALUE","KEEP_NAME_ONLY"}:
                audit["med_rejected_by_config"]+=1;continue
            std=classification.get("standard_name")
            if std != medmap.get(norm(row.get("drug_name"))):
                audit["med_config_mapping_mismatch"]+=1;continue
            stay=row["STAY"];h=float(row["HOURS"])
            buf.append({"STAY":stay,"HOURS":h,"NAME":std,"ACTION":classification["action"],
                        "VALUE":classification.get("value"),"UNIT":classification.get("unit"),
                        "QUANTITY_TYPE":classification.get("quantity_type"),
                        "SOURCE_TABLE":"MEDICATIONS","SOURCE_ID":token(row.get("drug_name")),
                        "EVIDENCE":classification.get("reason","")})
            kept.add(stay);first_hour[stay]=min(first_hour.get(stay,math.inf),h)
            common._flush(sink,buf)
        metrics["clean_samples"]=len(kept)
    sink.write(buf)
    audit["medication_raw_rows_scanned"]=nraw
    audit["medication_clean_stays"]=len(kept)
    print(f"    INSPIRE confirmed administrations: {len(kept):,}/{len(cohort):,} ICU stays",flush=True)


def phenotyping(raw_dir:Path,mapping_dir:Path,cohort:pd.DataFrame,label:Path,
                chunk_size:int,audit:Counter,progress:bool):
    with (mapping_dir/"core_disease_config_icd10.yaml").open(encoding="utf-8") as f:
        cfg=yaml.safe_load(f) or {}
    classes=[name for name,v in cfg.items() if isinstance(v,dict) and v.get("use_in_benchmark",True) is not False]
    if not classes:
        raise ValueError("No enabled diseases in core_disease_config_icd10.yaml")
    lookup=defaultdict(set)
    for name in classes:
        for code in cfg[name].get("icd10_codes",[]) or []:
            root=re.sub(r"[^A-Za-z0-9]","",str(code)).upper()[:3]
            if len(root)==3:lookup[root].add(name)   # one ICD root may map to MULTIPLE diseases
    path=source(raw_dir,"diagnosis",required=False)
    positive=defaultdict(set)
    if path is not None:
        # diagnosis is subject/time-based and lacks ICU stay ID.
        # Map to the HOSPITAL ADMISSION containing diagnosis chart_time;
        # keep across multiple ICU intervals in same admission, like MIMIC.
        admissions=cohort[["SUBJECT_ID","HADM_ID","ADMITTIME_MIN","DISCHTIME_MIN",
                           "INTIME_MIN","OUTTIME_MIN"]].drop_duplicates().copy()
        admissions["ADMITTIME_MIN"]=admissions.ADMITTIME_MIN.fillna(admissions.INTIME_MIN)
        admissions["DISCHTIME_MIN"]=admissions.DISCHTIME_MIN.fillna(admissions.OUTTIME_MIN)
        admissions=admissions.groupby(["SUBJECT_ID","HADM_ID"],as_index=False).agg(
            {"ADMITTIME_MIN":"min","DISCHTIME_MIN":"max"})
        nrows=0
        metrics={"total_samples":len(cohort),"linked_samples":0,"clean_samples":0}
        for chunk in chunks(path,("subject_id","chart_time","icd10_cm"),(),chunk_size,progress,metrics):
            nrows+=len(chunk)
            chunk["subject_id"]=chunk.subject_id.map(sid)
            chunk["chart_min"]=pd.to_numeric(chunk.chart_time,errors="coerce")
            chunk["root"]=chunk.icd10_cm.fillna("").astype(str).str.replace(
                r"[^A-Za-z0-9]","",regex=True).str.upper().str[:3]
            chunk=chunk[(chunk.subject_id!="") & chunk.chart_min.notna() & chunk.root.isin(lookup)].copy()
            if chunk.empty:continue
            chunk["_diagnosis_source_row"] = np.arange(len(chunk),dtype=np.int64)
            assigned=chunk.merge(admissions,left_on="subject_id",right_on="SUBJECT_ID",how="inner")
            assigned=assigned[(assigned.chart_min>=assigned.ADMITTIME_MIN)&
                              (assigned.chart_min<=assigned.DISCHTIME_MIN)].copy()
            if assigned.empty:continue
            # If two admissions overlap, do not assign one diagnosis to both.
            count=assigned.groupby("_diagnosis_source_row")["HADM_ID"].transform("nunique")
            audit["ambiguous_diagnosis_assignments_rejected"] += int((count>1).sum())
            assigned=assigned[count==1]
            for row in assigned.itertuples(index=False):
                positive[(row.SUBJECT_ID,row.HADM_ID)].update(lookup.get(row.root,set()))
        audit["diagnosis_raw_rows_scanned"]=nrows
    rows=[]
    for row in tqdm(cohort.itertuples(index=False),total=len(cohort),desc="Phenotyping ICU samples",
                    unit="stays",dynamic_ncols=True,disable=not progress):
        names=positive.get((row.SUBJECT_ID,row.HADM_ID),set())
        rows.append({"STAY":row.STAY,**{name:int(name in names) for name in classes}})
    pd.DataFrame(rows,columns=["STAY",*classes]).to_csv(label/"phenotyping.csv",index=False)
    audit["phenotyping_labeled_stays"]=len(rows) if path is not None else 0
    audit["phenotype_positive_stays"]=sum(any(row[n] for n in classes) for row in rows)
    if path is None:
        # Without a diagnosis file the all-zero matrix would be false negatives.
        # Preserve schema but blank all labels.
        with (label/"phenotyping.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["STAY",*classes])
            for stay in cohort.STAY:w.writerow([stay]+[""]*len(classes))
    return classes


def readmission(cohort:pd.DataFrame,all_icu:pd.DataFrame,label:Path,
               audit:Counter,progress:bool):
    by_subject={s:list(g.sort_values("INTIME_MIN").itertuples(index=False))
                for s,g in all_icu.groupby("SUBJECT_ID")}
    rows=[]
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),
                  desc="Readmission ICU samples",unit="stays",dynamic_ncols=True,
                  disable=not progress):
        future=[x for x in by_subject.get(r.SUBJECT_ID,[]) if
                x.ICUSTAY_ID!=r.ICUSTAY_ID and x.INTIME_MIN >= r.OUTTIME_MIN]
        nx=min(future,key=lambda x:x.INTIME_MIN) if future else None
        lag=(nx.INTIME_MIN-r.OUTTIME_MIN)/60. if nx else None
        eligible=not bool(r.IN_ICU_MORTALITY)
        obj={"STAY":r.STAY,"ICUSTAY_ID":r.ICUSTAY_ID,"ELIGIBLE":int(eligible),
             "NEXT_ICUSTAY_ID":nx.ICUSTAY_ID if nx else "",
             "NEXT_HADM_ID":nx.HADM_ID if nx else "",
             "SAME_HADM_NEXT_ICU":int(nx.HADM_ID==r.HADM_ID) if nx else "",
             "HOURS_TO_NEXT_ICU":round(lag,4) if lag is not None else ""}
        for h,c in READMISSION_WINDOWS:
            obj[f"READMISSION_{c}"]=(1 if eligible and lag is not None and lag<=h else "")
        rows.append(obj)
    pd.DataFrame(rows).to_csv(label/"icu_readmission.csv",index=False)
    audit["readmission_verified_positive_48h"]=sum(x.get("READMISSION_48h")==1 for x in rows)
    audit["readmission_negative_labels_not_inferred"] = len(rows)


def no_prescriptions(cohort:pd.DataFrame,mapping_dir:Path,label:Path,
                    audit:Counter,progress:bool):
    df=pd.read_csv(mapping_dir/"Mapping_medication_label.csv",dtype=str).fillna("")
    if "INSPIRE_SOURCE_IDENTIFIERS" not in df or "STANDARD_NAME" not in df:
        raise ValueError("Mapping_medication_label.csv missing INSPIRE_SOURCE_IDENTIFIERS / STANDARD_NAME")
    if df.INSPIRE_SOURCE_IDENTIFIERS.str.strip().replace("[]","").ne("").any():
        raise RuntimeError("INSPIRE prescription mapping now has sources; implement real targets before generating")
    names=sorted(set(df.STANDARD_NAME.dropna().astype(str).str.strip())-{''})
    with (label/"medication_prescription_binary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f);writer.writerow(["STAY",*names])
        for stay in tqdm(cohort.STAY,desc="Prescription labels unavailable",unit="stays",
                         dynamic_ncols=True,disable=not progress):
            writer.writerow([stay]+[""]*len(names))
    audit["prescription_label_classes_unavailable"]=len(names)
    audit["prescription_labeled_stays"]=0
    return len(names)


def temporal(cohort:pd.DataFrame,first_hour:dict,label:Path,
             los_sink:common.ParquetSink,dec_sink:common.ParquetSink,
             sample_rate:float,audit:Counter,progress:bool):
    mortality=[];lbuf=[];dbuf=[];decomp_labeled=0
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),
                  desc="LOS/decomp ICU samples",unit="stays",dynamic_ncols=True,
                  disable=not progress):
        first=first_hour.get(r.STAY,math.inf)
        total_h=float(r.LOS_HOURS)
        death_h=(float(r.DEATHTIME_MIN)-float(r.INTIME_MIN))/60. if pd.notna(r.DEATHTIME_MIN) else math.inf
        if total_h>=48 and first<=48:
            mortality.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":48.,
                              "Y_TRUE":float(r.IN_HOSPITAL_MORTALITY)})
        if not math.isfinite(first):
            audit["stays_without_input_events"]+=1;continue
        for t in np.arange(0.,total_h,sample_rate):
            if t<=common.MIN_PREDICTION_HOURS or t<=first:continue
            t=float(round(t,4))
            lbuf.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":t,
                         "Y_TRUE":float(round(total_h-t,4))})
            common._flush(los_sink,lbuf)
            # For non-deaths (no inhosp death time) use 0 only if outcomes can
            # be interpreted as observed in-hospital survival. No fake hour.
            if t<=death_h:
                val=float(int(math.isfinite(death_h) and 0<=death_h-t<=common.DECOMP_HORIZON_HOURS))
                dbuf.append({"STAY":r.STAY,"PERIOD_LENGTH_HOURS":t,"Y_TRUE":val})
                common._flush(dec_sink,dbuf);decomp_labeled+=1
    los_sink.write(lbuf);dec_sink.write(dbuf)
    pd.DataFrame(mortality,columns=["STAY","PERIOD_LENGTH_HOURS","Y_TRUE"]).to_csv(
        label/"mortality_48h.csv",index=False)
    audit["mortality_48h_samples"]=len(mortality)
    audit["los_temporal_samples"]=los_sink.total
    audit["decomp_temporal_samples"]=dec_sink.total
    audit["decomp_valid_labels"]=decomp_labeled


def write_metadata(cohort:pd.DataFrame,inp:Path,aud:Path):
    static=["STAY","AGE","GENDER","RACE_ETHNICITY","ADMISSION_TYPE","ICU_TYPE","PRIOR_ICU_STAYS"]
    cohort[static].to_csv(inp/"static.csv",index=False)
    metadata=["STAY","SUBJECT_ID","HADM_ID","ICUSTAY_ID","SOURCE_OP_ID","SOURCE_OP_IDS",
              "INTIME_MIN","OUTTIME_MIN","ADMITTIME_MIN","DISCHTIME_MIN","DEATHTIME_MIN",
              "LOS_HOURS","IN_ICU_MORTALITY","IN_HOSPITAL_MORTALITY","OPERATIONS_FOR_ICU"]
    cohort[metadata].to_csv(aud/"cohort_metadata_NOT_INPUT.csv",index=False)


def run(*,raw_dir:Path,mapping_dir:Path,output_dir:Path,
        seed:int=42,train_ratio:float=.8,split_unit:str="stay",
        chunk_size:int=300_000,sample_rate:float=1.,force:bool=False,
        progress:bool=True):
    raw_dir,mapping_dir,output_dir=map(Path,(raw_dir,mapping_dir,output_dir))
    for req in ("Mapping_observation.csv","Mapping_medication.csv",
                "Mapping_medication_label.csv","Mapping_procedure.csv",
                "unified_feature_config.py","unified_medication_config.py",
                "core_disease_config_icd10.yaml"):
        if not (mapping_dir/req).is_file():
            raise FileNotFoundError(f"Missing HarmoICU/mapping/{req}")
    for req in ("operations","parameters"):
        source(raw_dir,req)
    obs_cfg=common.load_module(mapping_dir/"unified_feature_config.py","harmoicu_inspire_observation_config")
    med_cfg=common.load_module(mapping_dir/"unified_medication_config.py","harmoicu_inspire_medication_config")
    recipes=getattr(obs_cfg,"FEATURE_RECIPES",None)
    if not isinstance(recipes,dict):
        raise ValueError("unified_feature_config.py must export FEATURE_RECIPES")
    obsmap,unmatched=load_observation_mapping(mapping_dir,source(raw_dir,"parameters"),recipes)
    medmap=load_medication_mapping(mapping_dir/"Mapping_medication.csv")
    validate_medications_against_config(medmap,med_cfg)
    proc=pd.read_csv(mapping_dir/"Mapping_procedure.csv",dtype=str).fillna("")
    if "INSPIRE" not in proc.columns or proc["INSPIRE"].str.strip().ne("").any():
        raise RuntimeError("INSPIRE Procedure mapping updated; implement approved source handling first")
    if output_dir.exists() and not force:
        raise RuntimeError(f"Output already exists: {output_dir}. Use --force to overwrite.")
    tmp=output_dir.with_name(output_dir.name+"__INCOMPLETE")
    if tmp.exists():
        if not force:
            raise RuntimeError(f"Incomplete prior run exists: {tmp}; use --force to clear it")
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    inp,lab,split,aud=(tmp/x for x in ("Input","Label","Split","Audit"))
    for p in (inp,lab,split,aud):p.mkdir()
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
    sinks_closed=False
    try:
        print("\n[Stage 1/8] INSPIRE ICU admissions, deduplicated surgical episodes & static",flush=True)
        cohort,all_icu=make_cohort(raw_dir,audit,progress)
        if cohort.empty:raise RuntimeError("No adult INSPIRE ICU stays satisfy 18 <= AGE < 150")
        parts=common.make_split(cohort,seed=seed,ratio=train_ratio,unit=split_unit)
        parts.to_csv(split/"train_test.csv",index=False)
        for part in ("train","test"):
            parts[parts.PARTITION==part].to_csv(split/(part+"_stays.csv"),index=False)
        audit["train_stays"]=int((parts.PARTITION=="train").sum())
        audit["test_stays"]=int((parts.PARTITION=="test").sum())
        write_metadata(cohort,inp,aud)
        print("\n[Stage 2/8] INSPIRE retrospective phenotyping from diagnosis.csv",flush=True)
        classes=phenotyping(raw_dir,mapping_dir,cohort,lab,chunk_size,audit,progress)
        print("\n[Stage 3/8] ICU readmission (only observed positive; uncertain negatives null)",flush=True)
        readmission(cohort,all_icu,lab,audit,progress)
        first_hour={}
        print("\n[Stage 4/8] ICU-window observations (labs, vitals, ward_vitals)",flush=True)
        observations(raw_dir,cohort,obsmap,recipes,sinks["observation"],first_hour,audit,chunk_size,progress)
        print("\n[Stage 5/8] Verified administered medications",flush=True)
        medication_inputs(raw_dir,cohort,medmap,med_cfg,sinks["medication"],first_hour,
                          audit,chunk_size,progress)
        print("\n[Stage 6/8] Approved ICU procedure mapping (none in this mapping release)",flush=True)
        audit["approved_procedure_events"] = 0
        print("\n[Stage 7/8] Prescription labels unavailable: preserve NULL labels",flush=True)
        rx_count=no_prescriptions(cohort,mapping_dir,lab,audit,progress)
        print("\n[Stage 8/8] Mortality 48h, actual ICU LOS and hourly Decompensation",flush=True)
        temporal(cohort,first_hour,lab,sinks["los"],sinks["decomp"],sample_rate,audit,progress)
        for sink in sinks.values():sink.close()
        sinks_closed=True
        # Schema-consistent empty procedure files and duration summary.
        common.write_procedure_duration_summary(inp/"procedure_continuous.parquet",
                                                inp/"procedure_continuous_duration_by_stay.csv")
        pd.DataFrame(unmatched,columns=["NAME","SOURCE_IDENTIFIER","REASON"]).to_csv(
            aud/"unresolved_parameter_mapping.csv",index=False)
        summary={
            "database":"INSPIRE","data_dir":str(raw_dir),"mapping_dir":str(mapping_dir),
            "seed":seed,"split_unit":split_unit,"train_ratio":train_ratio,
            "sample_rate_hours":sample_rate,"chunk_size":chunk_size,
            "source_time_unit":"minutes relative to deidentified initial admission",
            "icu_stay_definition":"distinct (subject_id, hadm_id, icuin_time, icuout_time), not op_id alone",
            "age_rule":"18 <= source AGE < 150; source anonymized age unchanged",
            "static_provenance":{
                "AGE":"operations.age (anonymized five-year bins)",
                "GENDER":"operations.sex",
                "RACE_ETHNICITY":"UNKNOWN (no source counterpart)",
                "ADMISSION_TYPE":"UNKNOWN (emop is surgery urgency, not admission type)",
                "ICU_TYPE":"UNKNOWN (not present as standardized ICU ward type)",
                "PRIOR_ICU_STAYS":"observed earlier distinct INSPIRE ICU intervals only; incomplete history",
            },
            "mortality_label":"reported in-hospital death (inhosp_death_time); exact minute offset",
            "decomp_label":"death within next 24 hours using actual relative minute precision",
            "los_label":"icuout_time - icuin_time (hours)",
            "phenotyping":"ICD10_CM three-character roots, admission-assigned, retrospective",
            "readmission_label":"positive only for observed next surgery-linked distinct ICU stay; unverified negatives NULL",
            "readmission_limitation":"INSPIRE only records ICU stays within 24h following surgery; not all admissions",
            "prescription_label":"unavailable; approved INSPIRE prescription identifiers count=0; NULL matrix",
            "medication_input":"actual administered INSPIRE medications, name-only; dose not inferred",
            "procedure_input":"empty, no approved INSPIRE source in strict Mapping_procedure.csv",
            "no_hospital_readmission_label":True,
            "phenotype_class_count":len(classes),"prescription_class_count":rx_count,
            "ins_observation_feature_count":len({x[0] for by in obsmap.values() for infos in by.values() for x in infos}),
            "ins_medication_name_count":len(set(medmap.values())),
            "unresolved_parameter_mapping_items":len(unmatched),
            "output_parquet_rows":{k:v.total for k,v in sinks.items()},
            "counts":dict(sorted(audit.items())),
            "split_warning":"Stay-level random split may put one subject in both train/test" if split_unit=="stay" else "Patient-level split",
        }
        (aud/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
        with (aud/"counts.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f);w.writerow(["METRIC","COUNT"]);w.writerows(sorted(audit.items()))
        (aud/"README.txt").write_text(
            "HarmoICU INSPIRE Stage1. ICU sample is distinct (subject, admission, ICU time interval), NOT operation.\n"
            "Intraoperative vitals do not automatically become ICU observations.\n"
            "Inputs: AGE, GENDER, RACE_ETHNICITY=UNKNOWN, ADMISSION_TYPE=UNKNOWN, ICU_TYPE=UNKNOWN,\n"
            "PRIOR_ICU_STAYS=previous observed ICU intervals only; clean observations and administered drugs.\n"
            "Labels: hospital mortality 48h, ICU LOS, ICD10 phenotyping, 24h decomp (true minute death time).\n"
            "Readmission: verified positives only, all unproven negatives missing.\n"
            "No prescription-only source or ICU procedure Mapping for INSPIRE. No fictitious targets.\n"
            "Source operations/diagnoses/future outcome times are audit metadata, never model input.\n",
            encoding="utf-8")
        if output_dir.exists():shutil.rmtree(output_dir)
        tmp.rename(output_dir)
        print(f"\n[DONE] INSPIRE: {len(cohort):,} ICU stays; output {output_dir}",flush=True)
    except Exception:
        print(f"[FAILED] Partial output remains at {tmp}. Remove it or use --force.",flush=True)
        raise
    finally:
        if not sinks_closed:
            for sink in sinks.values():
                try:sink.close()
                except Exception:pass


if __name__=="__main__":
    raise SystemExit("Use: cd D:\\CODE\\PRISM\\HarmoICU; python run_stage1.py --db INSPIRE")
