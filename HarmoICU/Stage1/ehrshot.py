#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage 1 | EHRSHOT **full OMOP table dumps**.

Launch: python run_stage1.py --db EHRSHOT [--data-dir ...] [--force]
Same four output groups and task filenames as MIMIC3/MIMIC4; all input tables
read-only. One visit_detail_id = one distinct ICU stay, including several ICU
stays in the same visit_occurrence_id. No hospital-readmission/discharge label.

Differences from MIMIC:
- visit_detail start/end DATETIME must be known to define a precise ICU stay.
- time-granular observation attribution uses a unique matching ICU window;
  explicit, inconsistent visit_detail_id is never silently overridden.
- OMOP DRUG_EXPOSURE is used as INPUT only if unified medication config says
  drug_type_concept_id means proven administration. Prescription records
  (drug_type_concept_id=32833) are LABEL-ONLY and require a validated,
  source-specific Mapping_medication_label.csv identifier; unknown negatives
  are kept NULL until Rx ingredient mapping is exhaustively validated.
- EHRSHOT has no approved procedure source: outputs are valid empty Parquets.
- Date-only death cannot identify an hourly 24h deterioration outcome. Unknown
  death times generate missing labels instead of invented 23:59:59 timestamps.
- ICU readmission negatives need patient observation through the window; else
  the label is missing (right-censored). Positive observed return is retained.

Requires Python 3.10+, pandas, numpy, pyarrow, pyyaml, tqdm. Reuses the
stable interfaces in Stage1/mimic3.py, without running MIMIC-III.
"""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from . import mimic3 as shared

STAY_PREFIX = "EHRSHOT_"
VALID_ICU = re.compile(r"\b(?:ICU|MICU|SICU|NICU|PICU|CICU|CCU)\b|intensive\s+care|critical\s+care|coronary\s+care",re.I)
WINDOWS = [(48, "48h"), (168, "7d"), (336, "14d"), (720, "30d")]
OBS_CONFIG = {
    "MEASUREMENT": ("measurement", "measurement_source_value", "measurement_concept_id",
                    "measurement_source_concept_id", "measurement_datetime", "measurement_date"),
    "OBSERVATION": ("observation", "observation_source_value", "observation_concept_id",
                    "observation_source_concept_id", "observation_datetime", "observation_date"),
}
RX_TYPE = "32833"  # Prescription written; never treated as administered drug.
RX_SCHEMA = {
    "STAY": shared.STR, "NAME": shared.STR,
    "DRUG_CONCEPT_ID": shared.STR,
    "PRESCRIPTION_STARTTIME": shared.STR,
    "TIME_PRECISION": shared.STR,
    "DRUG_TYPE_CONCEPT_ID": shared.STR,
}


def clean(x: Any) -> str:
    if x is None or pd.isna(x):
        return ""
    v = str(x).strip()
    return "" if v.lower() in ("nan","none","nat","<na>") else shared.norm_id(v)


def ntoken(x: Any) -> str:
    return re.sub(r"\s+", " ", clean(x)).casefold()


def valid_time(x: Any) -> pd.Timestamp | pd.NaT:
    try:
        return pd.to_datetime(x, errors="coerce")
    except (ValueError, OverflowError, TypeError):
        return pd.NaT


def field(s: pd.Series, name: str, default="") -> pd.Series:
    return s[name] if name in s.columns else pd.Series(default,index=s.index,dtype="object")


def source_table(raw_dir: Path, name: str, *, required=True) -> Path | None:
    """Find file in root, OMOP/ or a single EHRSHOT extraction folder, CSV/GZ."""
    raw_dir=Path(raw_dir)
    dirs=[raw_dir,raw_dir/"OMOP",raw_dir/"omop",raw_dir/"full_omop",raw_dir/"data"]
    dirs += [p for p in raw_dir.iterdir() if p.is_dir() and p.name.lower().startswith("ehrshot")]
    for directory in dirs:
        if directory.is_dir():
            by_name={f.name.casefold():f for f in directory.iterdir() if f.is_file()}
            for ext in (".csv",".csv.gz"):
                if name.casefold()+ext in by_name:
                    return by_name[name.casefold()+ext]
    if required:
        raise FileNotFoundError(f"Missing EHRSHOT OMOP table {name}.csv[.gz] in {raw_dir}. "
                                "This processor requires the FULL OMOP table release, not the flat EHRSHOT event CSV.")
    return None


def header(path: Path) -> dict[str,str]:
    return {str(c).casefold():str(c) for c in pd.read_csv(path,nrows=0).columns}


def read_small(path: Path, required: list[str], optional: list[str]=()) -> pd.DataFrame:
    names=header(path)
    missing=[c for c in required if c.casefold() not in names]
    if missing:raise ValueError(f"{path.name} missing required columns: {missing}")
    keep={c.casefold() for c in required+optional if c.casefold() in names}
    frame=pd.read_csv(path,dtype=str,usecols=lambda c:c.casefold() in keep,
                      keep_default_na=False,low_memory=False)
    frame.columns=frame.columns.str.lower()
    for col in optional:
        if col not in frame:frame[col]=""
    return frame


def chunks(path:Path,cols:list[str],size:int,progress:bool,desc:str,metrics:dict|None=None):
    names=header(path)
    usecols=[names[k.casefold()] for k in cols if k.casefold() in names]
    for df in shared._chunk_read(path,size=size,dtype=str,usecols=usecols,
                                 progress_label=desc,progress=progress,sample_metrics=metrics):
        df.columns=df.columns.str.lower()
        yield df


def best_exact_datetime(frame:pd.DataFrame, exact:str, fallback:str|None=None)->pd.Series:
    """Source-wise, row-wise precision. Fallback is for hospital date boundaries only."""
    exact_dt=shared.dt(field(frame,exact))
    if fallback:
        fallback_dt=shared.dt(field(frame,fallback))
        return exact_dt.where(exact_dt.notna(),fallback_dt)
    return exact_dt


def concept_catalog(path: Path, names_by_table:dict, progress:bool,chunk_size:int,
                    extra_ids:set[str]|None=None):
    """One-pass lookup for only mapped observation names, ICU care concepts,
    units, and categorical values. Never load millions of concepts in memory."""
    by_table=defaultdict(lambda:defaultdict(set))
    for table,mp in names_by_table.items():
        for norm,concept in mp.items():by_table[table][norm].add(concept)
    lookup_by_id=defaultdict(set)
    concepts={};count=0
    for part in chunks(path,["concept_id","concept_name","concept_code","domain_id","vocabulary_id"],
                       chunk_size,progress,"OMOP concept dictionary"):
        if "concept_id" not in part or "concept_name" not in part:
            raise ValueError("concept.csv must have concept_id and concept_name")
        count+=len(part)
        for optional in ("concept_code","domain_id"):
            if optional not in part:part[optional]=""
        for cid,cname,ccode,domain in part[["concept_id","concept_name","concept_code","domain_id"]].itertuples(index=False,name=None):
            cid=clean(cid)
            if not cid:continue
            name=ntoken(cname)
            if name in names_by_table.get("measurement",{}):
                lookup_by_id[("measurement",cid)].add(names_by_table["measurement"][name])
            if name in names_by_table.get("observation",{}):
                lookup_by_id[("observation",cid)].add(names_by_table["observation"][name])
            if (ntoken(domain)=="unit" or (extra_ids and cid in extra_ids)):
                concepts[cid]=(clean(cname),clean(ccode))
            # OMOP common categorical response concepts; name lookup only when
            # code is reliably a small categorical answer, not arbitrary lab names.
            if name in {"positive","negative","yes","no","present","absent","trace","normal","abnormal"}:
                concepts[cid]=(clean(cname),clean(ccode))
    return lookup_by_id,concepts,count


def observation_mapping(path:Path):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    if not {"UMLS_Name","EHRSHOT_IDs"}.issubset(df.columns):
        raise ValueError("Mapping_observation.csv needs UMLS_Name/EHRSHOT_IDs")
    mapping={"measurement":{},"observation":{}}
    bad=[]
    for row in df.itertuples(index=False):
        name=row.UMLS_Name.strip()
        # Literal | may occur INSIDE the OMOP concept name, so only split before a
        # next 'measurement:' or 'observation:' namespace.
        for item in re.split(r"\s*\|\s*(?=(?:measurement|observation):)",str(row.EHRSHOT_IDs),flags=re.I):
            item=item.strip()
            if not item:continue
            if ":" not in item:
                bad.append((name,item));continue
            table,concept_name=item.split(":",1)
            table=table.casefold().strip()
            concept_name=ntoken(concept_name)
            if table not in mapping or not concept_name:
                bad.append((name,item));continue
            if concept_name in mapping[table] and mapping[table][concept_name]!=name:
                raise ValueError(f"EHRSHOT mapping ambiguous: {table}:{item}")
            mapping[table][concept_name]=name
    if bad:raise ValueError(f"Unparseable EHRSHOT observation mapping: {bad[:10]}")
    return mapping


def medication_mapping(path:Path):
    result={}
    with path.open(encoding="utf-8-sig",newline="") as file:
        reader=csv.DictReader(file)
        col="EHRSHOT_SOURCE_IDENTIFIERS"
        if not {"STANDARD_NAME",col}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} missing {col}")
        for row in reader:
            name=row["STANDARD_NAME"].strip()
            for entry in json.loads(row[col] or "[]"):
                if clean(entry.get("source_table")).upper()!="DRUG_EXPOSURE":
                    raise ValueError(f"Non-drug_exposure EHRSHOT mapping: {entry}")
                kind=clean(entry.get("id_type")).upper()
                if kind not in {"OMOP_DRUG_CONCEPT_ID","OMOP_DRUG_SOURCE_CONCEPT_ID"}:
                    raise ValueError(f"Unexpected EHRSHOT drug ID kind: {entry}")
                sid=clean(entry.get("source_id"))
                key=(kind,sid)
                if key in result and result[key]!=name:raise ValueError(f"Conflicting EHRSHOT drug mapping {key}")
                result[key]=name
    return result


def make_cohort(raw_dir:Path,audit:Counter,progress:bool,chunk_size:int):
    person_path=source_table(raw_dir,"person")
    visit_path=source_table(raw_dir,"visit_occurrence")
    detail_path=source_table(raw_dir,"visit_detail")
    concepts=source_table(raw_dir,"concept",required=False)
    death_path=source_table(raw_dir,"death",required=False)
    person=read_small(person_path,["person_id"],["gender_source_value","gender_concept_id",
        "race_source_value","race_concept_id","ethnicity_source_value","ethnicity_concept_id",
        "birth_datetime","year_of_birth"])
    visit=read_small(visit_path,["visit_occurrence_id","person_id"],["visit_source_value",
        "visit_start_datetime","visit_end_datetime","visit_start_date","visit_end_date",
        "admitting_source_value"])
    detail=read_small(detail_path,["visit_detail_id","person_id","visit_occurrence_id"],
        ["visit_detail_source_value","visit_detail_concept_id",
        "visit_detail_start_datetime","visit_detail_end_datetime",
        "visit_detail_start_date","visit_detail_end_date"])
    for name in ("person_id","visit_occurrence_id"):
        if name in detail:detail[name]=detail[name].map(clean)
        if name in visit:visit[name]=visit[name].map(clean)
        if name in person:person[name]=person[name].map(clean)
    detail["visit_detail_id"]=detail["visit_detail_id"].map(clean)
    audit["all_visit_detail_rows"]=len(detail)
    if detail.visit_detail_id.eq("").any():
        audit["missing_visit_detail_id"]=int(detail.visit_detail_id.eq("").sum())
        detail=detail[detail.visit_detail_id.ne("")].copy()
    raw_name=field(detail,"visit_detail_source_value").fillna("").astype(str)
    detail["_icu_concept_name"]=""
    icu_flag=raw_name.str.contains(VALID_ICU,na=False)
    if concepts and "visit_detail_concept_id" in detail:
        interested=set(detail.loc[~icu_flag,"visit_detail_concept_id"].map(clean))-{""}
        concept_names={}
        if interested:
            for part in chunks(concepts,["concept_id","concept_name"],chunk_size,progress,"ICU concept names"):
                hit=part[part["concept_id"].map(clean).isin(interested)]
                concept_names.update(dict(zip(hit.concept_id.map(clean),hit.concept_name.astype(str))))
        detail["_icu_concept_name"]=detail.visit_detail_concept_id.map(clean).map(concept_names).fillna("")
        icu_flag|=detail._icu_concept_name.str.contains(VALID_ICU,na=False)
    detail=detail[icu_flag].copy()
    audit["icu_detail_rows_by_source_or_concept"]=len(detail)
    if detail.empty:raise RuntimeError("No ICU-like visit_detail rows found. Audit ICU source/concept strings.")
    # Exact ICU clock time is required; date-only entries cannot establish a 6h/48h ICU episode.
    detail["INTIME"]=best_exact_datetime(detail,"visit_detail_start_datetime")
    detail["OUTTIME"]=best_exact_datetime(detail,"visit_detail_end_datetime")
    audit["icu_detail_excluded_without_exact_clocktime"]=int((detail.INTIME.isna()|detail.OUTTIME.isna()).sum())
    detail=detail.dropna(subset=["INTIME","OUTTIME"])
    detail=detail[detail.OUTTIME>detail.INTIME].copy()
    detail=detail.drop_duplicates("visit_detail_id",keep="first")
    detail=detail.rename(columns={"person_id":"SUBJECT_ID","visit_occurrence_id":"HADM_ID",
                                   "visit_detail_id":"ICUSTAY_ID"})
    detail=detail.sort_values(["SUBJECT_ID","INTIME","ICUSTAY_ID"]).reset_index(drop=True)
    all_icu=detail[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","INTIME","OUTTIME"]].copy()
    # History calculated before cohort exclusion, strictly prior starts (not future events).
    by_patient=defaultdict(list)
    for t in all_icu.itertuples(index=False):by_patient[t.SUBJECT_ID].append(t.INTIME)
    for v in by_patient.values():v.sort()
    detail["PRIOR_ICU_STAYS"]=[bisect_left(by_patient[p],t) for p,t in zip(detail.SUBJECT_ID,detail.INTIME)]
    visit["ADMITTIME"]=best_exact_datetime(visit,"visit_start_datetime","visit_start_date")
    visit["DISCHTIME"]=best_exact_datetime(visit,"visit_end_datetime","visit_end_date")
    # End of last recorded visit defines an observation horizon, NOT guaranteed external follow-up.
    end=visit["DISCHTIME"].where(visit["DISCHTIME"].notna(),visit["ADMITTIME"])
    patient_last_seen=pd.DataFrame({"SUBJECT_ID":visit.person_id,"END":end}).groupby("SUBJECT_ID")["END"].max()
    visit=visit.drop_duplicates("visit_occurrence_id").rename(columns={
        "person_id":"SUBJECT_ID","visit_occurrence_id":"HADM_ID"})
    detail=detail.merge(visit[["SUBJECT_ID","HADM_ID","ADMITTIME","DISCHTIME",
                               "visit_source_value"]],on=["SUBJECT_ID","HADM_ID"],how="left",validate="many_to_one")
    person=person.drop_duplicates("person_id").rename(columns={"person_id":"SUBJECT_ID"})
    detail=detail.merge(person,on="SUBJECT_ID",how="left",validate="many_to_one")
    detail["LOS_HOURS"]=(detail.OUTTIME-detail.INTIME).dt.total_seconds()/3600
    detail["AGE"]=np.nan
    births=shared.dt(field(detail,"birth_datetime"))
    years=pd.to_numeric(field(detail,"year_of_birth"),errors="coerce")
    values=[]
    for t,b,y in tqdm(zip(detail.INTIME,births,years),total=len(detail),
                      desc="EHRSHOT AGE screening",unit="stays",dynamic_ncols=True,disable=not progress):
        if pd.notna(b):values.append(shared.age_at_icu(t,b))
        elif pd.notna(y):values.append(float(t.year-int(y)))
        else:values.append(np.nan)
    detail["AGE"]=values
    before=len(detail)
    # Match current MIMIC3/MIMIC4 cohort policy: valid positive ICU duration,
    # AGE 18..149. Do not restore the legacy EHRSHOT >=6h/density exclusion.
    detail=detail[detail.AGE.ge(18)&detail.AGE.lt(150)].copy()
    audit["icu_excluded_age"]=before-len(detail)
    detail["STAY"]=STAY_PREFIX+detail.ICUSTAY_ID.astype(str)
    # Gender/race values are often sparse in OMOP tables. Keep missing as UNKNOWN.
    gender=field(detail,"gender_source_value").astype(str).str.upper().str.strip()
    gcode=field(detail,"gender_concept_id").map(clean)
    detail["GENDER"]=gender.map({"M":"MALE","F":"FEMALE","MALE":"MALE","FEMALE":"FEMALE"})
    detail.loc[detail.GENDER.isna()&gcode.eq("8507"),"GENDER"]="MALE"
    detail.loc[detail.GENDER.isna()&gcode.eq("8532"),"GENDER"]="FEMALE"
    detail["GENDER"]=detail.GENDER.fillna("UNKNOWN")
    race=field(detail,"race_source_value").astype(str)
    race_id=field(detail,"race_concept_id").map(clean)
    race=race.where(race.str.strip().ne(""),race_id.map({
        "8527":"White","8516":"Black","8515":"Asian",
        "8557":"Native Hawaiian or Other Pacific Islander","8657":"Unknown"
    }).fillna(""))
    eth=field(detail,"ethnicity_source_value").astype(str)
    eth_id=field(detail,"ethnicity_concept_id").map(clean)
    eth=eth.where(eth.str.strip().ne(""),eth_id.map({
        "38003563":"Hispanic or Latino","38003564":"Not Hispanic or Latino"
    }).fillna(""))
    def is_hispanic_positive(txt):
        txt=str(txt).strip().upper().replace("_"," ")
        if any(neg in txt for neg in ("NOT HISPANIC","NON HISPANIC","NON-HISPANIC",
                                        "NOT LATINO","NON LATINO","NON-LATINO")):
            return False
        return ("HISPANIC" in txt or "LATINO" in txt or "LATINA" in txt)
    composite=[e if is_hispanic_positive(e) else r for r,e in zip(race,eth)]
    detail["RACE_ETHNICITY"]=[shared.standard_race(s) if clean(s) else "UNKNOWN" for s in composite]
    detail["ICU_TYPE"]=field(detail,"visit_detail_source_value").replace("",np.nan).fillna(
        field(detail,"_icu_concept_name").replace("",np.nan)).fillna("UNKNOWN").astype(str).str.upper()
    detail["ADMISSION_TYPE"]=field(detail,"visit_source_value").replace("","UNKNOWN").fillna("UNKNOWN").astype(str).str.upper()
    detail["FIRST_CAREUNIT"]=detail.ICU_TYPE
    detail["LAST_CAREUNIT"]=detail.ICU_TYPE
    detail["LAST_OBSERVED_TIME"]=detail.SUBJECT_ID.map(patient_last_seen)
    detail["DEATHTIME"]=pd.NaT
    detail["DEATH_DATE"]=pd.NaT
    death_source_available=bool(death_path)
    audit["death_source_available"]=int(death_source_available)
    if death_path:
        death=read_small(death_path,["person_id"],["death_datetime","death_date"])
        death["person_id"]=death.person_id.map(clean)
        death["_dt"]=best_exact_datetime(death,"death_datetime")
        death["_date"]=shared.dt(field(death,"death_date")).dt.normalize()
        death=death.sort_values("_date",na_position="last").drop_duplicates("person_id")
        detail["DEATHTIME"]=detail.SUBJECT_ID.map(death.set_index("person_id")["_dt"])
        detail["DEATH_DATE"]=detail.SUBJECT_ID.map(death.set_index("person_id")["_date"])
        audit["death_rows"] =len(death)
        audit["death_with_precise_datetime"]=int(death._dt.notna().sum())
        audit["death_with_date"]=int(death._date.notna().sum())
    def death_flag(in_t,out_t,d_t,d_d):
        if pd.isna(in_t) or pd.isna(out_t) or not death_source_available:return np.nan
        if pd.notna(d_t):return int(in_t<=d_t<=out_t)
        if pd.isna(d_d):return 0
        # Day-level mortality: boundary-day death may be before admission or after discharge.
        if d_d>in_t.normalize() and d_d<out_t.normalize():return 1
        if d_d==in_t.normalize() or d_d==out_t.normalize():return np.nan
        return 0
    detail["IN_HOSPITAL_MORTALITY"]=[death_flag(a,b,dt,dd) for a,b,dt,dd in zip(
        detail.ADMITTIME,detail.DISCHTIME,detail.DEATHTIME,detail.DEATH_DATE)]
    detail["IN_ICU_MORTALITY"]=[death_flag(a,b,dt,dd) for a,b,dt,dd in zip(
        detail.INTIME,detail.OUTTIME,detail.DEATHTIME,detail.DEATH_DATE)]
    detail=detail.sort_values(["SUBJECT_ID","INTIME","ICUSTAY_ID"]).reset_index(drop=True)
    audit["eligible_icustays"]=len(detail)
    audit["eligible_patients"]=int(detail.SUBJECT_ID.nunique())
    audit["valid_all_icu_stays"] =len(all_icu)
    print(f"    EHRSHOT eligible: {len(detail):,} ICU visits / {audit['eligible_patients']:,} patients",flush=True)
    return detail,all_icu


def attach_to_icu(part:pd.DataFrame,cohort:pd.DataFrame,event_time:str, audit:Counter):
    """Assign exact visit_detail_id first; otherwise unique patient+visit+time.
    Rows with a present but wrong detail id are rejected, not recovered.
    Date-only source timestamps are prefiltered by caller.
    """
    if part.empty:return part
    f=part.copy().reset_index(drop=True)
    f["_row"]=np.arange(len(f))
    f["_time"]=shared.dt(field(f,event_time))
    f=f[f._time.notna()].copy()
    if f.empty:return f
    for c in ("person_id","visit_occurrence_id","visit_detail_id"):
        if c not in f:f[c]=""
        f[c]=f[c].map(clean)
    f=f[f.person_id.ne("")].copy()
    if f.empty:return f
    f["_has_detail"]=f.visit_detail_id.ne("")
    st=cohort[["SUBJECT_ID","HADM_ID","ICUSTAY_ID","INTIME","OUTTIME","STAY"]].copy()
    explicit=f[f._has_detail].merge(st,left_on=["person_id","visit_detail_id"],
                                right_on=["SUBJECT_ID","ICUSTAY_ID"],how="inner")
    if not explicit.empty:
        # A nonempty visit_occurrence_id must also agree with the original visit.
        explicit=explicit[explicit.visit_occurrence_id.eq("") |
                          explicit.visit_occurrence_id.eq(explicit.HADM_ID)].copy()
    fallback=f[~f._has_detail].merge(st,left_on=["person_id","visit_occurrence_id"],
                                 right_on=["SUBJECT_ID","HADM_ID"],how="inner")
    joined=pd.concat([explicit,fallback],ignore_index=True) if not explicit.empty or not fallback.empty else pd.DataFrame()
    if joined.empty:return joined
    joined=joined[joined._time.ge(joined.INTIME)&joined._time.le(joined.OUTTIME)].copy()
    if joined.empty:return joined
    valid=joined.groupby("_row")["STAY"].transform("nunique").eq(1)
    audit["ambiguous_icu_attribution_rows"]+=int(joined.loc[~valid,"_row"].nunique())
    joined=joined[valid].drop_duplicates(["_row","STAY"])
    joined["HOURS"]=((joined._time-joined.INTIME).dt.total_seconds()/3600).round(4)
    return joined


def make_observations(raw_dir:Path,cohort:pd.DataFrame,obsmap:dict,recipes:dict,
                      sink:shared.ParquetSink,first_hour:dict,audit:Counter,
                      chunk_size:int,progress:bool):
    concept_path=source_table(raw_dir,"concept")
    id_lookup,unit_info,n_concepts=concept_catalog(concept_path,obsmap,progress,chunk_size)
    audit["concept_dictionary_rows_scanned"]=n_concepts
    for table,(file_name,source_col,concept_col,source_concept_col,tcol,tdate) in OBS_CONFIG.items():
        path=source_table(raw_dir,file_name)
        metrics={"total_samples":len(cohort),"linked_samples":0,"clean_samples":0}
        raw_n=0;linked=set();kept=set();buffer=[]
        cols=["person_id","visit_occurrence_id","visit_detail_id",
              source_col,concept_col,source_concept_col,tcol,tdate,
              "value_as_number","value_source_value","value_as_concept_id",
              "value_as_string","unit_source_value","unit_concept_id"]
        has_exact_datetime = tcol in header(path)
        for part in chunks(path,cols,chunk_size,progress,file_name.upper(),metrics):
            raw_n+=len(part)
            if part.empty:continue
            for c in ("person_id",tcol,source_col,concept_col,source_concept_col):
                if c not in part:part[c]=""
            if part.person_id.eq("").all():
                raise ValueError(f"{file_name} lacks person_id")
            # Need precise timestamp for timed event; date field alone is not sufficient.
            if not has_exact_datetime: # do not fabricate time from date-only observations
                audit[f"{file_name}_no_datetime_field"]+=len(part)
                continue
            source_match=part[source_col].map(ntoken).map(obsmap[file_name])
            concept_vals=part[concept_col].map(clean)
            src_concept_vals=part[source_concept_col].map(clean)
            concept_match=[id_lookup.get((file_name,x),set())|id_lookup.get((file_name,y),set())
                           for x,y in zip(concept_vals,src_concept_vals)]
            labels=[]
            for a,b in zip(source_match,concept_match):
                names=set(b)
                if isinstance(a,str) and a:names.add(a)
                labels.append(next(iter(names)) if len(names)==1 else "")
            part["_feature"]=labels
            part=part[part._feature.ne("")].copy()
            audit[f"{file_name}_mapped_raw"]+=len(part)
            if part.empty:continue
            attributed=attach_to_icu(part,cohort,tcol,audit)
            if attributed.empty:continue
            linked.update(attributed.STAY.unique());metrics["linked_samples"]=len(linked)
            for x in attributed.to_dict("records"):
                recipe=recipes.get(x["_feature"])
                if recipe is None:
                    audit["unconfigured_obs_concepts"]+=1;continue
                value_number=x.get("value_as_number")
                value_text=x.get("value_source_value") or x.get("value_as_string") or ""
                if not value_text and clean(x.get("value_as_concept_id")) in unit_info:
                    value_text=unit_info[clean(x.get("value_as_concept_id"))][0]
                unit=x.get("unit_source_value") or ""
                if not clean(unit) and clean(x.get("unit_concept_id")) in unit_info:
                    cname,ccode=unit_info[clean(x.get("unit_concept_id"))]
                    # Concept Code is often UCUM and better than display name.
                    unit=ccode or cname
                result=shared.classify_observation(value_text,value_number,unit,recipe)
                if result is None:
                    audit["observation_bad_value_or_unit"]+=1;continue
                val,std_unit=result
                st=x["STAY"];hrs=float(x["HOURS"])
                buffer.append({"STAY":st,"HOURS":hrs,"NAME":x["_feature"],
                               "FEATURE_TYPE":recipe.get("feature_type", ""),"VALUE":val,
                               "STANDARD_UNIT":std_unit,"SOURCE_TABLE":table,
                               "SOURCE_ID":clean(x.get(concept_col)) or clean(x.get(source_col))})
                first_hour[st]=min(first_hour.get(st,math.inf),hrs)
                kept.add(st)
                shared._flush(sink,buffer)
            metrics["clean_samples"]=len(kept)
        sink.write(buffer)
        audit[f"{file_name}_raw_rows"]=raw_n
        audit[f"{file_name}_linked_icu_stays"]=len(linked)
        audit[f"{file_name}_clean_icu_stays"]=len(kept)
        print(f"    {file_name}: raw={raw_n:,} linked={len(linked):,}/{len(cohort):,} "
              f"clean={len(kept):,}/{len(cohort):,}",flush=True)


def make_medications(raw_dir:Path,cohort:pd.DataFrame,medmap:dict,medcfg,
                     sink:shared.ParquetSink,first_hour:dict,audit:Counter,
                     chunk_size:int,progress:bool):
    path=source_table(raw_dir,"drug_exposure")
    admin_ids={sid for (kind,sid) in medmap if kind=="OMOP_DRUG_CONCEPT_ID"}
    source_ids={sid for (kind,sid) in medmap if kind=="OMOP_DRUG_SOURCE_CONCEPT_ID"}
    metrics={"total_samples":len(cohort),"linked_samples":0,"clean_samples":0}
    linked=set();kept=set();buffer=[];raw_n=0
    cols=["person_id","visit_occurrence_id","visit_detail_id","drug_concept_id",
          "drug_source_concept_id","drug_type_concept_id","drug_exposure_start_datetime",
          "drug_exposure_start_date","quantity","dose_unit_source_value"]
    for chunk in chunks(path,cols,chunk_size,progress,"DRUG_EXPOSURE (verified admin)",metrics):
        raw_n+=len(chunk)
        needed={"person_id","drug_concept_id","drug_type_concept_id","drug_exposure_start_datetime"}
        if not needed.issubset(chunk):raise ValueError(f"drug_exposure missing {sorted(needed-set(chunk))}")
        good=chunk.drug_concept_id.map(clean).isin(admin_ids)
        if source_ids and "drug_source_concept_id" in chunk:
            good|=chunk.drug_source_concept_id.map(clean).isin(source_ids)
        chunk=chunk[good].copy()
        audit["drug_mapped_raw"]+=len(chunk)
        if chunk.empty:continue
        assigned=attach_to_icu(chunk,cohort,"drug_exposure_start_datetime",audit)
        if assigned.empty:continue
        linked.update(assigned.STAY.unique());metrics["linked_samples"]=len(linked)
        for x in assigned.to_dict("records"):
            result=medcfg.classify_medication_event("EHRSHOT","DRUG_EXPOSURE",x)
            if result.get("action")!="KEEP_NAME_ONLY":
                audit["drug_admin_not_verified"]+=1;continue
            key1=medmap.get(("OMOP_DRUG_CONCEPT_ID",clean(x.get("drug_concept_id"))))
            key2=medmap.get(("OMOP_DRUG_SOURCE_CONCEPT_ID",clean(x.get("drug_source_concept_id"))))
            if result.get("standard_name") not in {key1,key2}:
                audit["drug_mapping_mismatch"]+=1;continue
            st=x["STAY"];hrs=float(x["HOURS"])
            buffer.append({"STAY":st,"HOURS":hrs,"NAME":result["standard_name"],
                          "ACTION":"KEEP_NAME_ONLY","VALUE":None,"UNIT":None,"QUANTITY_TYPE":None,
                          "SOURCE_TABLE":"DRUG_EXPOSURE", "SOURCE_ID":clean(x.get("drug_concept_id")),
                          "EVIDENCE":result.get("reason","")})
            first_hour[st]=min(first_hour.get(st,math.inf),hrs)
            kept.add(st)
            shared._flush(sink,buffer)
        metrics["clean_samples"]=len(kept)
    sink.write(buffer)
    audit["drug_exposure_raw_rows"]=raw_n
    audit["drug_exposure_clean_icu_stays"]=len(kept)
    print(f"    EHRSHOT actual administrations: {len(kept):,}/{len(cohort):,} ICU stays",flush=True)


def make_pheno(raw_dir:Path,mapping_dir:Path,cohort:pd.DataFrame,
               label_dir:Path,audit:Counter,chunk_size:int,progress:bool):
    with (mapping_dir/"core_disease_config_icd10.yaml").open(encoding="utf-8") as f:
        diseases=yaml.safe_load(f)
    names=[];icd9=defaultdict(set);icd10=defaultdict(set)
    for name,cfg in diseases.items():
        if not isinstance(cfg,dict) or cfg.get("use_in_benchmark",True) is False:continue
        names.append(str(name))
        for code in cfg.get("codes") or []:icd9[str(code).upper().replace(".","")].add(name)
        for code in cfg.get("icd10_codes") or []:
            code=str(code).upper().replace(".","")
            if code:icd10[code[:3]].add(name)
    path=source_table(raw_dir,"condition_occurrence")
    by_visit=defaultdict(set)
    for row in cohort.itertuples(index=False):by_visit[(row.SUBJECT_ID,row.HADM_ID)].add(row.STAY)
    st_by_detail={(row.SUBJECT_ID,row.ICUSTAY_ID):row.STAY for row in cohort.itertuples(index=False)}
    labels=defaultdict(set);raw_n=0;matches=0
    cols=["person_id","visit_occurrence_id","visit_detail_id","condition_source_value",
          "condition_source_concept_id","condition_concept_id","condition_start_datetime"]
    for chunk in chunks(path,cols,chunk_size,progress,"CONDITION_OCCURRENCE"):
        raw_n+=len(chunk)
        needed={"person_id","visit_occurrence_id","condition_source_value"}
        if not needed.issubset(chunk):raise ValueError(f"condition_occurrence missing {sorted(needed-set(chunk))}")
        for x in chunk.to_dict("records"):
            code=clean(x.get("condition_source_value")).upper().replace(".","")
            if not code:continue
            hits=icd9.get(code,set()) | icd10.get(code[:3],set())
            if not hits:continue
            p,h,d=(clean(x.get(k)) for k in ("person_id","visit_occurrence_id","visit_detail_id"))
            if d:
                candidates=[st_by_detail[(p,d)]] if (p,d) in st_by_detail else []
            else:
                # Diagnosis is a hospital-visit label, hence multiple ICU stays
                # within one admission legitimately inherit the same phenotype.
                candidates=by_visit.get((p,h),set())
            for st in candidates:labels[st].update(hits);matches+=1
    rows=[]
    for st in tqdm(cohort.STAY,total=len(cohort),desc="Phenotyping ICU samples",
                   unit="stays",dynamic_ncols=True,disable=not progress):
        found=labels.get(st,set())
        rows.append({"STAY":st,**{n:int(n in found) for n in names}})
    pd.DataFrame(rows,columns=["STAY",*names]).to_csv(label_dir/"phenotyping.csv",index=False)
    audit["condition_occurrence_raw_rows"]=raw_n
    audit["phenotyping_stays"] =len(rows)
    audit["phenotyping_concepts"]=len(names)
    audit["phenotyping_matched_stay_disease_rows"] =matches
    return names


def make_readmission(cohort:pd.DataFrame,all_icu:pd.DataFrame,label_dir:Path,
                     audit:Counter,progress:bool):
    by_patient=defaultdict(list)
    for r in all_icu.itertuples(index=False):
        by_patient[r.SUBJECT_ID].append((r.INTIME,r.ICUSTAY_ID,r.HADM_ID))
    for seq in by_patient.values():seq.sort()
    rows=[]
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),
                  desc="Readmission ICU samples",unit="stays",dynamic_ncols=True,disable=not progress):
        seq=by_patient[r.SUBJECT_ID]
        pos=bisect_left(seq,(r.OUTTIME,"",""))
        while pos<len(seq) and seq[pos][1]==r.ICUSTAY_ID:pos+=1
        next_icu=seq[pos] if pos<len(seq) else None
        delay=(next_icu[0]-r.OUTTIME).total_seconds()/3600 if next_icu else None
        # Known ICU death (or unknown on boundary day) is a competing outcome.
        eligible=pd.notna(r.IN_ICU_MORTALITY) and not bool(r.IN_ICU_MORTALITY)
        last_seen=r.LAST_OBSERVED_TIME
        obj={"STAY":r.STAY,"ICUSTAY_ID":r.ICUSTAY_ID,"ELIGIBLE":int(eligible),
             "NEXT_ICUSTAY_ID":next_icu[1] if next_icu else "",
             "NEXT_HADM_ID":next_icu[2] if next_icu else "",
             "SAME_HADM_NEXT_ICU":int(next_icu[2]==r.HADM_ID) if next_icu else 0,
             "HOURS_TO_NEXT_ICU":round(delay,4) if delay is not None else ""}
        for hours,label in WINDOWS:
            observed = bool(pd.notna(last_seen) and last_seen>=r.OUTTIME+pd.Timedelta(hours=hours))
            has_return=bool(delay is not None and 0<=delay<=hours)
            is_valid=bool(eligible and (has_return or observed))
            obj[f"READMISSION_{label}"]=int(has_return) if is_valid else ""
            obj[f"VALID_{label}"]=int(is_valid)
        rows.append(obj)
    pd.DataFrame(rows).to_csv(label_dir/"icu_readmission.csv",index=False)
    audit["readmission_stays"]=len(rows)
    for _,label in WINDOWS:audit[f"readmission_valid_{label}"]=sum(x[f"VALID_{label}"] for x in rows)



def load_prescription_mapping(path: Path) -> tuple[list[str], dict[str,str]]:
    """Read exact OMOP drug_concept_id prescriptions; reject pending identifiers."""
    names=[]; mapping={}
    with Path(path).open(encoding="utf-8-sig",newline="") as fh:
        reader=csv.DictReader(fh)
        required={"STANDARD_NAME","EHRSHOT_SOURCE_IDENTIFIERS"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: Rx mapping missing {required-set(reader.fieldnames or [])}")
        for row in reader:
            name=row["STANDARD_NAME"].strip()
            if not name or name in names:
                raise ValueError(f"{path}: missing/duplicate Rx STANDARD_NAME: {name!r}")
            names.append(name)
            for entry in json.loads(row.get("EHRSHOT_SOURCE_IDENTIFIERS") or "[]"):
                table=clean(entry.get("source_table")).upper()
                kind=clean(entry.get("id_type")).upper()
                sid=clean(entry.get("source_id"))
                typ=clean(entry.get("drug_type_concept_id"))
                state=clean(entry.get("mapping_status")).upper()
                if table!="DRUG_EXPOSURE" or kind!="OMOP_DRUG_CONCEPT_ID" or not sid:
                    raise ValueError(f"Invalid EHRSHOT Prescription identifier {entry}")
                if typ != RX_TYPE or state != "VERIFIED_RX_SOURCE_AND_IDENTITY":
                    raise ValueError(f"Unverified EHRSHOT Rx mapping {name}/{sid}: "
                                     f"requires drug_type_concept_id={RX_TYPE} and "
                                     "mapping_status=VERIFIED_RX_SOURCE_AND_IDENTITY")
                if sid in mapping and mapping[sid]!=name:
                    raise ValueError(f"EHRSHOT Rx concept ID {sid} maps to multiple drugs")
                mapping[sid]=name
    if not mapping:
        raise ValueError("No verified EHRSHOT Rx identifiers in Mapping_medication_label.csv; "
                         "run repair_ehrshot_rx.py dry-run and --apply first")
    return names,mapping


def rx_parse_times(values:pd.Series)->pd.Series:
    """Mixed ISO/date datetime parsing with explicit guard for parsing failures."""
    raw=values.astype("string").str.strip().replace({"":pd.NA,"nan":pd.NA,"NaT":pd.NA})
    try:
        dates=pd.to_datetime(raw,format="mixed",errors="coerce")
    except (TypeError,ValueError):
        dates=pd.to_datetime(raw,errors="coerce")
    # Pandas versions differ in mixed-format handling. Retry missing rows using
    # individually parsed timestamps, without silently accepting invented times.
    missing=dates.isna() & raw.notna()
    if missing.any():
        dates.loc[missing]=raw.loc[missing].map(lambda x: pd.to_datetime(x,errors="coerce"))
    return dates


def make_prescriptions(raw_dir:Path,cohort:pd.DataFrame,
                       names:list[str],rxmap:dict[str,str],
                       label_dir:Path|None,sink:shared.ParquetSink|None,
                       audit:Counter,chunk_size:int=300_000,progress:bool=True,
                       write_output:bool=True)->None:
    """Assign strictly verified Rx type-32833 records to a unique ICU stay.

    Exact timestamps require precise ICU overlap; date-only and midnight are
    conservatively matched by ICU calendar-day overlap. A known detail ID must
    agree with the stay and hospital visit; it is never silently overridden.

    Important: partial class mapping means absent Rx evidence is UNKNOWN, not 0.
    Output only positive=1 for mapped, uniquely attributable prescriptions.
    """
    if not rxmap:
        raise ValueError("EHRSHOT Rx mapping is empty")
    required={"STAY","SUBJECT_ID","HADM_ID","ICUSTAY_ID","INTIME","OUTTIME"}
    if not required.issubset(cohort.columns):
        raise ValueError(f"EHRSHOT Rx cohort missing {sorted(required-set(cohort.columns))}")
    st=cohort[list(required)].copy()
    for k in ("SUBJECT_ID","HADM_ID","ICUSTAY_ID","STAY"):
        st[k]=st[k].map(clean)
    for k in ("INTIME","OUTTIME"):
        st[k]=rx_parse_times(st[k])
    st=st.loc[st.INTIME.notna()&st.OUTTIME.notna()&(st.OUTTIME>st.INTIME)]
    audit["rx_cohort_valid_exact_windows"]=len(st)
    if st.empty:
        raise RuntimeError("EHRSHOT Rx: 0 valid ICU windows; inspect metadata INTIME/OUTTIME format. "
                           "Do NOT create Rx labels before fixing source timestamps")
    st=st.rename(columns={"SUBJECT_ID":"_PERSON","HADM_ID":"_VISIT",
                           "ICUSTAY_ID":"_DETAIL"})
    st["_START_DAY"]=st.INTIME.dt.normalize()
    st["_END_DAY"]=st.OUTTIME.dt.normalize()
    known={n:i for i,n in enumerate(names)}
    stay_pos={clean(k):i for i,k in enumerate(cohort.STAY)}
    # A positive-only evidence matrix: unknown and unvalidated negatives = NA.
    positives:dict[str,set[str]]=defaultdict(set)
    path=source_table(raw_dir,"drug_exposure")
    cols=["person_id","visit_occurrence_id","visit_detail_id","drug_concept_id",
          "drug_type_concept_id","drug_exposure_start_datetime","drug_exposure_start_date"]
    raw_cols=set(header(path))
    if not {"person_id","drug_concept_id","drug_type_concept_id"}.issubset(raw_cols):
        raise ValueError(f"{path}: missing required Rx source identifiers")
    if not {"drug_exposure_start_datetime","drug_exposure_start_date"}&raw_cols:
        raise ValueError(f"{path}: no Rx timestamp/date fields")
    metrics={"total_samples":len(cohort),"linked_samples":0,"clean_samples":0}
    linked_stays=set()
    out_buf=[]
    for batch in chunks(path,cols,chunk_size,progress,"EHRSHOT DRUG_EXPOSURE RX (label only)",metrics):
        audit["rx_source_rows_scanned"]+=len(batch)
        good=field(batch,"drug_type_concept_id").map(clean).eq(RX_TYPE)
        part=batch.loc[good].copy()
        audit["rx_source_type_32833_rows"]+=len(part)
        if part.empty:continue
        part["_DRUG"]=field(part,"drug_concept_id").map(clean)
        part=part[part._DRUG.isin(rxmap)].copy()
        audit["rx_verified_mapping_source_rows"]+=len(part)
        if part.empty:continue
        for k,field_name in (("_PERSON","person_id"),("_VISIT","visit_occurrence_id"),
                             ("_DETAIL","visit_detail_id")):
            part[k]=field(part,field_name).map(clean)
        source_datetime=field(part,"drug_exposure_start_datetime").astype("string").str.strip()
        exact=rx_parse_times(source_datetime)
        fallback=rx_parse_times(field(part,"drug_exposure_start_date"))
        part["_TIME"]=exact.where(exact.notna(),fallback)
        # Midnight might be a true event but indistinguishable from date-only.
        part["_DAY_ONLY"]=(exact.isna() | source_datetime.str.fullmatch(
          r"\d{4}-\d\d-\d\d(?:[ T]00:00:00(?:\.0+)?)?",na=False)).fillna(True)
        missing_ts=part._TIME.isna()
        audit["rx_verified_rows_unparseable_datetime"]+=int(missing_ts.sum())
        part=part.loc[~missing_ts].copy()
        if part.empty:continue
        # Explicit detail ID is authoritative. Missing detail may fall back to
        # person+visit. Never use person-only linkage.
        part["_ROW"]=np.arange(len(part),dtype="int64")
        explicit=part[part._DETAIL.ne("")].merge(st,on=["_PERSON","_DETAIL"],how="inner",suffixes=("","_ICU"))
        fallback_rows=part[part._DETAIL.eq("") & part._VISIT.ne("")].merge(
            st,on=["_PERSON","_VISIT"],how="inner",suffixes=("","_ICU"))
        if not explicit.empty:
            explicit=explicit[explicit._VISIT.eq("")|explicit._VISIT.eq(explicit._VISIT_ICU)].copy()
        if not fallback_rows.empty and "_VISIT_ICU" in fallback_rows:
            fallback_rows=fallback_rows.drop(columns=["_VISIT_ICU"])
        if not explicit.empty and "_VISIT_ICU" in explicit:
            explicit=explicit.drop(columns=["_VISIT_ICU"])
        joined=pd.concat([explicit,fallback_rows],ignore_index=True)
        if joined.empty:continue
        day=joined._DAY_ONLY.astype(bool)
        valid=(day & joined._TIME.dt.normalize().between(joined._START_DAY,joined._END_DAY)) | (
              ~day & joined._TIME.between(joined.INTIME,joined.OUTTIME))
        joined=joined.loc[valid].copy()
        if joined.empty:continue
        candidates=joined.groupby("_ROW")["STAY"].transform("nunique")
        audit["rx_ambiguous_multistay_source_rows"]+=int(joined.loc[candidates>1,"_ROW"].nunique())
        joined=joined.loc[candidates.eq(1)].drop_duplicates(["_ROW","STAY"])
        audit["rx_icu_attributed_source_rows"]+=len(joined)
        fields=list(joined.columns)
        for vals in joined.itertuples(index=False,name=None):
            row=dict(zip(fields,vals))
            stay=clean(row["STAY"]);cid=clean(row["_DRUG"])
            name=rxmap[cid]
            positives[stay].add(name)
            linked_stays.add(stay)
            if sink is not None:
                out_buf.append({"STAY":stay,"NAME":name,"DRUG_CONCEPT_ID":cid,
                                "PRESCRIPTION_STARTTIME":row["_TIME"].isoformat(),
                                "TIME_PRECISION":"day" if bool(row["_DAY_ONLY"]) else "timestamp",
                                "DRUG_TYPE_CONCEPT_ID":RX_TYPE})
                if len(out_buf)>=10_000:
                    sink.write(out_buf)
                    out_buf.clear()
        metrics["linked_samples"]=len(linked_stays)
        metrics["clean_samples"]=len(linked_stays)
    if sink is not None and out_buf:
        sink.write(out_buf)
    audit["rx_positive_stay_drug_pairs"]=sum(len(v) for v in positives.values())
    audit["rx_positive_stays"]=len(positives)
    audit["rx_mapped_label_classes"]=len(set(rxmap.values()))
    audit["rx_unmapped_classes_unknown"]=len(set(names)-set(rxmap.values()))
    if write_output:
        if label_dir is None:raise ValueError("label_dir is required to write Rx labels")
        path=Path(label_dir)/"medication_prescription_binary.csv"
        with path.open("w",encoding="utf-8-sig",newline="") as fh:
            writer=csv.writer(fh)
            writer.writerow(["STAY",*names])
            for stay in cohort.STAY:
                found=positives.get(clean(stay),set())
                writer.writerow([stay,*('1' if name in found else '' for name in names)])
    print(f"    EHRSHOT Rx: {audit['rx_mapped_label_classes']} mapped concepts, "
          f"{audit['rx_positive_stays']} positive ICU stays, "
          f"{audit['rx_positive_stay_drug_pairs']} stay/drug pairs "
          f"(absent evidence remains NA, not 0)",flush=True)


def make_temporal(cohort:pd.DataFrame,first_hour:dict,label_dir:Path,audit:Counter,
                 los_sink:shared.ParquetSink,decomp_sink:shared.ParquetSink,
                 sample_rate:float,progress:bool):
    mortality=[];losbuf=[];decbuf=[];valid_decomp=0
    for row in tqdm(cohort.itertuples(index=False),total=len(cohort),
                    desc="LOS/decomp ICU samples",unit="stays",dynamic_ncols=True,disable=not progress):
        stay=row.STAY;first=first_hour.get(stay,math.inf)
        total_h=float(row.LOS_HOURS)
        if total_h>=48 and first<=48:
            mortality.append({"STAY":stay,"PERIOD_LENGTH_HOURS":48.,
                              "Y_TRUE":float(row.IN_HOSPITAL_MORTALITY) if pd.notna(row.IN_HOSPITAL_MORTALITY) else None})
        if not math.isfinite(first):
            audit["stays_without_input_events"]+=1;continue
        for t in np.arange(0,total_h,sample_rate):
            if t<=shared.MIN_PREDICTION_HOURS or t<=first:continue
            t=float(round(t,4))
            losbuf.append({"STAY":stay,"PERIOD_LENGTH_HOURS":t,
                           "Y_TRUE":float(round(total_h-t,4))})
            shared._flush(los_sink,losbuf)
            label=None
            if pd.notna(row.DEATHTIME):
                death_h=(row.DEATHTIME-row.INTIME).total_seconds()/3600
                if t<=death_h:
                    label=float(int(row.IN_HOSPITAL_MORTALITY==1 and 0<=death_h-t<=24))
            elif pd.isna(row.DEATH_DATE):
                # Observed death only, with same incomplete surveillance caveat as
                # EHRSHOT mortality; no in-hospital death record means observed 0.
                if pd.notna(row.IN_HOSPITAL_MORTALITY) and row.IN_HOSPITAL_MORTALITY==0:
                    label=0.
            else:
                # Date-only death: don't fabricate an hourly death time. A fully
                # non-overlapping window can be certified negative; otherwise null.
                landmark=row.INTIME+pd.Timedelta(hours=t)
                end=landmark+pd.Timedelta(hours=24)
                day0=row.DEATH_DATE
                day1=day0+pd.Timedelta(days=1)
                if end<=day0 or landmark>=day1:
                    label=0.
            if label is not None:valid_decomp+=1
            decbuf.append({"STAY":stay,"PERIOD_LENGTH_HOURS":t,"Y_TRUE":label})
            shared._flush(decomp_sink,decbuf)
    los_sink.write(losbuf);decomp_sink.write(decbuf)
    pd.DataFrame(mortality,columns=["STAY","PERIOD_LENGTH_HOURS","Y_TRUE"]).to_csv(
        label_dir/"mortality_48h.csv",index=False)
    audit["mortality_48h_samples"]=len(mortality)
    audit["mortality_48h_labeled"]=sum(x["Y_TRUE"] is not None for x in mortality)
    audit["los_temporal_samples"]=los_sink.total
    audit["decomp_temporal_samples_total"]=decomp_sink.total
    audit["decomp_temporal_labeled"]=valid_decomp
    audit["decomp_temporal_missing"]=decomp_sink.total-valid_decomp


def validate_inputs(raw_dir:Path,mapping_dir:Path):
    for table in ("person","visit_occurrence","visit_detail","concept",
                  "measurement","observation","condition_occurrence","drug_exposure"):
        source_table(raw_dir,table)
    for name in ("Mapping_observation.csv","Mapping_medication.csv",
                 "Mapping_medication_label.csv","Mapping_procedure.csv",
                 "unified_feature_config.py","unified_medication_config.py",
                 "procedure_config.py","core_disease_config_icd10.yaml"):
        shared.required_file(mapping_dir,name)


def run(*,raw_dir:Path,mapping_dir:Path,output_dir:Path,seed:int=42,
        train_ratio:float=.8,split_unit:str="stay",chunk_size:int=300_000,
        sample_rate:float=1.,force:bool=False,progress:bool=True)->None:
    raw_dir,mapping_dir,output_dir=map(Path,(raw_dir,mapping_dir,output_dir))
    validate_inputs(raw_dir,mapping_dir)
    oc=shared.load_module(mapping_dir/"unified_feature_config.py","harmoicu_ehrshot_observation")
    mc=shared.load_module(mapping_dir/"unified_medication_config.py","harmoicu_ehrshot_medication")
    pc=shared.load_module(mapping_dir/"procedure_config.py","harmoicu_ehrshot_procedure")
    obsmap=observation_mapping(mapping_dir/"Mapping_observation.csv")
    if not isinstance(getattr(oc,"FEATURE_RECIPES",None),dict):
        raise ValueError("unified_feature_config.py must expose FEATURE_RECIPES")
    recipes=oc.FEATURE_RECIPES
    if {n for table in obsmap.values() for n in table.values()}-set(recipes):
        raise ValueError("EHRSHOT mapping has concepts absent from FEATURE_RECIPES")
    medmap=medication_mapping(mapping_dir/"Mapping_medication.csv")
    # Validate Rx mapping BEFORE multi-million-row input extraction begins.
    rx_names,rx_map=load_prescription_mapping(mapping_dir/"Mapping_medication_label.csv")
    for (kind,sid),name in medmap.items():
        if mc.SOURCE_MAPPING.get(("EHRSHOT","DRUG_EXPOSURE",kind,sid))!=name:
            raise ValueError(f"Unified med config mismatch: {kind}:{sid}")
    proc_map=pc.load_mapping(mapping_dir/"Mapping_procedure.csv")
    if any(db=="EHRSHOT" for db,_ in proc_map):
        raise ValueError("EHRSHOT procedure IDs unexpectedly present; implement approved strict normalization")
    if output_dir.exists() and not force:
        raise RuntimeError(f"Output exists: {output_dir}. Use --force to replace it")
    temp_dir=output_dir.with_name(output_dir.name+"__INCOMPLETE")
    if temp_dir.exists():
        if not force:raise RuntimeError(f"Incomplete run: {temp_dir}; use --force to restart")
        shutil.rmtree(temp_dir)
    inputs,labels,split,aud=(temp_dir/x for x in ("Input","Label","Split","Audit"))
    for d in (inputs,labels,split,aud):d.mkdir(parents=True,exist_ok=True)
    sinks={
        "observation":shared.ParquetSink(inputs/"observations.parquet",shared.INPUT_OBS_SCHEMA),
        "medication":shared.ParquetSink(inputs/"medications.parquet",shared.INPUT_MED_SCHEMA),
        "procedure_event":shared.ParquetSink(inputs/"procedure_events.parquet",shared.INPUT_PROC_SCHEMA),
        "procedure_continuous":shared.ParquetSink(inputs/"procedure_continuous.parquet",shared.INPUT_PROC_SCHEMA),
        "prescription_source":shared.ParquetSink(labels/"prescription_events.parquet",RX_SCHEMA),
        "los":shared.ParquetSink(labels/"los_hourly.parquet",shared.TEMPORAL_LABEL_SCHEMA),
        "decomp":shared.ParquetSink(labels/"decompensation_hourly.parquet",shared.TEMPORAL_LABEL_SCHEMA),
    }
    audit=Counter()
    try:
        print("\n[Stage 1/8] OMOP ICU visit_detail cohort + six static features",flush=True)
        cohort,all_icu=make_cohort(raw_dir,audit,progress,chunk_size)
        if cohort.empty:raise RuntimeError("No qualifying ICU stays; see visit_detail ICU names and timestamps")
        parts=shared.make_split(cohort,seed=seed,ratio=train_ratio,unit=split_unit)
        parts.to_csv(split/"train_test.csv",index=False)
        for p in ("train","test"):
            parts[parts.PARTITION==p].to_csv(split/f"{p}_stays.csv",index=False)
        audit["train_stays"]=int(parts.PARTITION.eq("train").sum())
        audit["test_stays"]=int(parts.PARTITION.eq("test").sum())
        shared.save_input_static(cohort,inputs,aud)
        print("\n[Stage 2/8] OMOP condition_occurrence / ICD phenotyping",flush=True)
        disease_names=make_pheno(raw_dir,mapping_dir,cohort,labels,audit,chunk_size,progress)
        print("\n[Stage 3/8] Observed ICU returns; 48h / 7d / 14d / 30d; censored labels masked",flush=True)
        make_readmission(cohort,all_icu,labels,audit,progress)
        print("\n[Stage 4/8] MEASUREMENT + OBSERVATION with concept/values/units",flush=True)
        first_hour={}
        make_observations(raw_dir,cohort,obsmap,recipes,sinks["observation"],
                          first_hour,audit,chunk_size,progress)
        print("\n[Stage 5/8] DRUG_EXPOSURE; strict admin only, never prescriptions",flush=True)
        make_medications(raw_dir,cohort,medmap,mc,sinks["medication"],
                         first_hour,audit,chunk_size,progress)
        print("\n[Stage 6/8] Procedures: no approved EHRSHOT mapping; empty Parquet",flush=True)
        audit["procedure_event_approved_source_ids"]=0
        audit["procedure_continuous_approved_source_ids"]=0
        print("\n[Stage 7/8] Prescription labels from validated OMOP drug_exposure type 32833",flush=True)
        make_prescriptions(raw_dir,cohort,rx_names,rx_map,labels,sinks["prescription_source"],
                           audit,chunk_size,progress)
        print("\n[Stage 8/8] Mortality 48h, hourly LOS + (time-aware) Decompensation",flush=True)
        make_temporal(cohort,first_hour,labels,audit,sinks["los"],sinks["decomp"],sample_rate,progress)
        for sink in sinks.values():sink.close()
        shared.write_procedure_duration_summary(inputs/"procedure_continuous.parquet",
                                                inputs/"procedure_continuous_duration_by_stay.csv")
        summary={"database":"EHRSHOT","release":"full OMOP table dumps (not flat events CSV)",
            "raw_dir":str(raw_dir),"mapping_dir":str(mapping_dir),
            "seed":seed,"train_ratio":train_ratio,"split_unit":split_unit,
            "sample_rate_hours":sample_rate,"chunk_size":chunk_size,
            "icu_sample":"one visit_detail_id per sample, even repeated in same visit_occurrence_id",
            "icu_time_policy":"exact visit_detail_*_datetime mandatory; date-only not promoted to exact time",
            "age_policy":"birth_datetime where present, else ICU intime year - year_of_birth; 18<=AGE<150",
            "mortality_caveat":"death_DATE lacks clock time; uncertain hospital-boundary death day labeled NA",
            "decomp_caveat":"day-only death cannot define precise 24h outcome; ambiguous hours have NA Y_TRUE",
            "readmission_caveat":"observed EHRSHOT ICU returns only; negatives require follow-up to window; does not prove no external ICU stay",
            "medication_input":"only drug_type_concept_id approved as administration by unified_medication_config; name only",
            "medication_label":"Verified OMOP drug_exposure type 32833; labels are positive-only evidence (1/NA), unverified absent prescriptions never converted to zero",
            "procedure":"NO approved EHRSHOT procedures; event/continuous outputs empty, not evidence of no treatment",
            "observations_map_concepts":len({v for mp in obsmap.values() for v in mp.values()}),
            "phenotyping_concepts":len(disease_names),"rx_global_concepts":len(rx_names),
            "parquet_rows":{name:s.total for name,s in sinks.items()},
            "counts":dict(sorted(audit.items()))}
        (aud/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
        with (aud/"counts.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f);writer.writerow(["METRIC","COUNT"]);writer.writerows(sorted(audit.items()))
        (aud/"README.txt").write_text(
            "EHRSHOT Stage1 full OMOP tables. INPUT = six static features + observation + confirmed medication administration.\n"
            "One ICU visit_detail_id = independent sample; no multi-ICU-visit exclusion.\n"
            "EHRSHOT Rx is 32833 verified prescriptions. 1 indicates matched order; blank means unknown (not negative).\n"
            "Death date-only; ambiguous mortality/decomp labels missing. Readmission negative requires observed horizon.\n"
            "Audit/cohort_metadata_NOT_INPUT.csv is NOT model input.\n",encoding="utf-8")
        if output_dir.exists():shutil.rmtree(output_dir)
        temp_dir.rename(output_dir)
        print(f"\n[DONE] EHRSHOT Stage 1: {len(cohort):,} ICU stays; "
              f"train={audit['train_stays']:,}, test={audit['test_stays']:,}; "
              f"observation rows={sinks['observation'].total:,}, "
              f"administration rows={sinks['medication'].total:,}\n"
              f"[DONE] Output: {output_dir}",flush=True)
    except Exception:
        for sink in sinks.values():
            try:sink.close()
            except Exception:pass
        print(f"[FAILED] Partial data: {temp_dir}. Use --force to restart.",flush=True)
        raise
