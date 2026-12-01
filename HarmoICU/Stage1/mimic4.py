#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage 1 | MIMIC-IV, same task/output protocol as MIMIC-III.

Run only via HarmoICU/run_stage1.py --db MIMIC4 [--data-dir ...].
The 4 historical MIMIC-IV scripts inform source-specific parsing, but do not
set cohort restrictions/split/labels. All raw EHR files are read-only.

STAY: MIMIC4_<stay_id>; every different ICU stay_id is an independent sample,
including multiple ICU stays in the same hadm_id and ICU care-unit changes.
AGE: anchor_age + (year(ICU intime) - anchor_year), 18 <= AGE < 150. Do NOT
recalculate age from DOB; this is the original MIMIC-IV age convention.

Outputs Stage1data/MIMIC4/{Input,Label,Split,Audit} with MIMIC-III file names.
No discharge-destination, hospital-readmission, or procedure-target labels.

MIMIC-IV source tables: hosp/patients, hosp/admissions, icu/icustays,
hosp/diagnoses_icd, hosp/labevents, icu/chartevents, icu/inputevents,
hosp/emar, hosp/prescriptions, icu/procedureevents (CSV or CSV.GZ).

Dependencies are the existing shared Stage1/mimic3.py utilities and the
current common eight-database HarmoICU/mapping/ files. MIMIC-III is NOT run.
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
import pyarrow as pa
import yaml
from tqdm.auto import tqdm

from . import mimic3 as shared

# Shared temporal rules; importing an older mimic3.py would silently reintroduce
# the invalid 24h negatives or death-truncated LOS values; fail before processing.
REQUIRED_TEMPORAL_POLICY = "strict_icu_death_24h_complete_window_v2_los_outtime_v1"

F64, STR = shared.F64, shared.STR
STAY_PREFIX = "MIMIC4_"

# MIMIC-IV prescriptions provide STARTTIME. Some entries are effectively
# date-granular (midnight or date-only), so they must not be invented as a
# precise intra-ICU timestamp; avoid ambiguous ICU-stay attribution.
RX_SCHEMA = {
    "STAY": STR, "NAME": STR, "FORMULARY_DRUG_CD": STR,
    "PRESCRIPTION_STARTTIME": STR, "TIME_PRECISION": STR,
}


def find_table(raw_dir: Path, domain: str, name: str, *, required: bool = True) -> Path | None:
    """Locate official MIMIC-IV files, accommodating .csv/.csv.gz and versions."""
    d = Path(raw_dir)
    folders = [d / domain, d, d / "mimic-iv" / domain, d / "mimiciv" / domain]
    folders += [p / domain for p in d.iterdir() if p.is_dir() and
                (p.name.lower().startswith("mimic-iv") or p.name.lower().startswith("mimiciv"))]
    for folder in folders:
        if not folder.is_dir():
            continue
        matches = {p.name.casefold(): p for p in folder.iterdir() if p.is_file()}
        for ext in (".csv", ".csv.gz"):
            candidate = matches.get((name + ext).casefold())
            if candidate is not None:
                return candidate
    if required:
        raise FileNotFoundError(f"Missing MIMIC-IV {domain}/{name}.csv[.gz] under {raw_dir}")
    return None


def _read_small(path: Path, required_cols: list[str], optional_cols: list[str] = ()) -> pd.DataFrame:
    cols = set(pd.read_csv(path, nrows=0).columns.str.upper())
    missing = set(required_cols) - cols
    if missing:
        raise ValueError(f"{path}: missing fields: {sorted(missing)}")
    chosen = set(required_cols) | (set(optional_cols) & cols)
    df = pd.read_csv(path, usecols=lambda c: c.upper() in chosen, low_memory=False)
    df.columns = df.columns.str.upper()
    for col in optional_cols:
        if col not in df:
            df[col] = np.nan
    return df


def _chunk4(path: Path, columns: list[str], *, size: int, progress: bool,
            desc: str, sample_metrics: dict | None = None, dtype: dict | None = None):
    """Use existing byte progress implementation with resilient CSV headers."""
    available = {x.casefold(): x for x in pd.read_csv(path, nrows=0).columns}
    chosen = [available[x.casefold()] for x in columns if x.casefold() in available]
    for chunk in shared._chunk_read(path, usecols=chosen, size=size,
                                   dtype=dtype, progress_label=desc,
                                   progress=progress, sample_metrics=sample_metrics):
        chunk.columns = chunk.columns.str.upper()
        yield chunk


def _metrics(n: int) -> dict:
    return {"total_samples": n, "linked_samples": 0, "clean_samples": 0}


def _store_mapping(path: Path, db: str, allowed_tables: set[str]) -> dict[tuple[str, str, str], str]:
    mapping: dict[tuple[str, str, str], str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        field = db + "_SOURCE_IDENTIFIERS"
        if not {"STANDARD_NAME", field}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing STANDARD_NAME or {field}")
        for row in reader:
            name = row["STANDARD_NAME"].strip()
            for obj in json.loads(row.get(field) or "[]"):
                table = str(obj.get("source_table", "")).upper().strip()
                kind = str(obj.get("id_type", "")).upper().strip()
                sid = str(obj.get("source_id", "")).strip()
                if table not in allowed_tables or not name or not sid or not kind:
                    raise ValueError(f"{path}: unapproved or incomplete {db} mapping: {obj}")
                key = (table, kind, sid)
                if key in mapping and mapping[key] != name:
                    raise ValueError(f"{path}: conflicting mapping {key}")
                mapping[key] = name
    return mapping


def _verify_med_config(mapping: dict, mod) -> None:
    # SOURCE_MAPPING identifiers for names are lowercased/whitespace-normalized.
    canon = lambda s: " ".join(str(s).strip().casefold().split())
    errors = []
    for (table, kind, sid), name in mapping.items():
        key = ("MIMIC4", table, kind, canon(sid))
        if mod.SOURCE_MAPPING.get(key) != name:
            errors.append((key, name, mod.SOURCE_MAPPING.get(key)))
    if errors:
        raise ValueError("Mapping_medication.csv differs from unified_medication_config.py "
                         f"for {len(errors)} MIMIC4 IDs; examples: {errors[:5]}")


def _observation_mapping(path: Path) -> dict[str, str]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"UMLS_Name", "MIMIC4_IDs"}.issubset(df.columns):
        raise ValueError("Mapping_observation.csv needs UMLS_Name and MIMIC4_IDs")
    result = {}
    for row in df.itertuples(index=False):
        for raw in re.findall(r"\d+", row.MIMIC4_IDs):
            if raw in result and result[raw] != row.UMLS_Name:
                raise ValueError(f"MIMIC4 ITEMID {raw} maps to multiple names")
            result[raw] = row.UMLS_Name
    return result


def make_cohort(raw_dir: Path, audit: Counter, progress: bool):
    print("[Cohort] MIMIC-IV patients/admissions/icustays; original anchor-age rule", flush=True)
    pats = _read_small(find_table(raw_dir,"hosp","patients"),
                       ["SUBJECT_ID","GENDER","ANCHOR_AGE","ANCHOR_YEAR"])
    adm = _read_small(find_table(raw_dir,"hosp","admissions"),
                      ["SUBJECT_ID","HADM_ID","ADMITTIME","DISCHTIME","DEATHTIME",
                       "HOSPITAL_EXPIRE_FLAG","ADMISSION_TYPE"], ["RACE","ETHNICITY"])
    icu = _read_small(find_table(raw_dir,"icu","icustays"),
                      ["SUBJECT_ID","HADM_ID","STAY_ID","INTIME","OUTTIME"],
                      ["FIRST_CAREUNIT","LAST_CAREUNIT"])
    for col in ("INTIME","OUTTIME"):
        icu[col] = shared.dt(icu[col])
    for col in ("ADMITTIME","DISCHTIME","DEATHTIME"):
        adm[col] = shared.dt(adm[col])
    for col in ("SUBJECT_ID","HADM_ID","STAY_ID"):
        icu[col] = pd.to_numeric(icu[col], errors="coerce")
    for col in ("SUBJECT_ID","HADM_ID"):
        adm[col] = pd.to_numeric(adm[col], errors="coerce")
    pats["SUBJECT_ID"] = pd.to_numeric(pats["SUBJECT_ID"],errors="coerce")
    icu = icu.dropna(subset=["SUBJECT_ID","HADM_ID","STAY_ID","INTIME","OUTTIME"])
    icu = icu[icu["OUTTIME"] > icu["INTIME"]].copy()
    icu = icu.drop_duplicates(subset=["STAY_ID"], keep="first")
    # Align with existing MIMIC3 shared task functions (ICUSTAY_ID is an
    # internal canonical column name; raw MIMIC-IV uses stay_id).
    icu = icu.rename(columns={"STAY_ID":"ICUSTAY_ID"})
    icu = icu.sort_values(["SUBJECT_ID","INTIME","ICUSTAY_ID"]).reset_index(drop=True)
    audit["raw_valid_icustays"] = len(icu)
    # Count EVERY earlier ICU ID before age/cohort/measurement selection.
    # Count strictly earlier INTIME only; simultaneous starts are not past.
    icu["PRIOR_ICU_STAYS"] = (
        icu.groupby("SUBJECT_ID",sort=False)["INTIME"].rank(method="min").astype("int64") - 1
    )
    all_icu = icu.copy()
    cohort = icu.merge(adm, on=["SUBJECT_ID","HADM_ID"],how="inner",validate="many_to_one")
    cohort = cohort.merge(pats,on="SUBJECT_ID",how="inner",validate="many_to_one")
    # EXACT original MIMIC-IV definition; do not use DATE_OF_BIRTH.
    age_values = np.full(len(cohort), np.nan, dtype=float)
    anchor_age = pd.to_numeric(cohort["ANCHOR_AGE"], errors="coerce").to_numpy(dtype=float)
    anchor_year = pd.to_numeric(cohort["ANCHOR_YEAR"], errors="coerce").to_numpy(dtype=float)
    intime_year = cohort["INTIME"].dt.year.to_numpy(dtype=float)
    with tqdm(total=len(cohort), desc="Cohort AGE screening", unit="stays",
              dynamic_ncols=True, disable=not progress) as bar:
        for left in range(0, len(cohort), 10_000):
            right = min(len(cohort), left + 10_000)
            age_values[left:right] = anchor_age[left:right] + intime_year[left:right] - anchor_year[left:right]
            bar.update(right - left)
    cohort["AGE"] = age_values
    age_mask = cohort["AGE"].between(18,150,inclusive="left")
    audit["excluded_age_or_invalid_anchor"] = int((~age_mask).sum())
    cohort = cohort[age_mask].copy()
    cohort["STAY"] = STAY_PREFIX + cohort["ICUSTAY_ID"].astype("int64").astype(str)
    cohort["GENDER"] = cohort["GENDER"].astype(str).str.upper().map({
        "M":"MALE","F":"FEMALE","MALE":"MALE","FEMALE":"FEMALE"
    }).fillna("UNKNOWN")
    # In MIMIC-IV the hospital admission demographic field is RACE.
    race = cohort["RACE"].where(cohort["RACE"].notna(),cohort["ETHNICITY"])
    cohort["RACE_ETHNICITY"] = race.map(shared.standard_race)
    cohort["ADMISSION_TYPE"] = cohort["ADMISSION_TYPE"].fillna("UNKNOWN").astype(str).str.upper()
    cohort["ICU_TYPE"] = cohort["FIRST_CAREUNIT"].fillna("UNKNOWN").astype(str).str.upper()
    cohort["IN_HOSPITAL_MORTALITY"] = (cohort["HOSPITAL_EXPIRE_FLAG"].fillna(0) == 1).astype(int)
    cohort["IN_ICU_MORTALITY"] = (
        (cohort["DEATHTIME"] >= cohort["INTIME"]) &
        (cohort["DEATHTIME"] <= cohort["OUTTIME"])
    ).astype(int)
    cohort["LOS_HOURS"] = (cohort["OUTTIME"]-cohort["INTIME"]).dt.total_seconds()/3600
    cohort = cohort.sort_values(["SUBJECT_ID","INTIME","ICUSTAY_ID"]).reset_index(drop=True)
    audit["eligible_icustays"] = len(cohort)
    audit["eligible_patients"] = int(cohort["SUBJECT_ID"].nunique())
    print(f"    Eligible: {len(cohort):,} ICU stays; {audit['eligible_patients']:,} patients; "
          f"excluded age: {audit['excluded_age_or_invalid_anchor']:,}", flush=True)
    return cohort,all_icu


def make_phenotyping(raw_dir: Path, mapping_dir: Path, cohort: pd.DataFrame,
                     out_dir: Path, audit: Counter, progress: bool) -> list[str]:
    with (mapping_dir/"core_disease_config_icd10.yaml").open(encoding="utf-8") as f:
        diseases=yaml.safe_load(f)
    if not isinstance(diseases,dict):
        raise ValueError("Disease YAML must be disease-name -> config mapping")
    names=[]; icd9=defaultdict(set); icd10=defaultdict(set)
    for name,cfg in diseases.items():
        if not isinstance(cfg,dict) or cfg.get("use_in_benchmark",True) is False:
            continue
        names.append(str(name))
        for code in cfg.get("codes") or []:
            icd9[str(code).strip().upper().replace(".","")].add(str(name))
        for code in cfg.get("icd10_codes") or []:
            # Follow MIMIC-IV original 3-character ICD-10 root convention.
            c=str(code).strip().upper().replace(".","")
            if c: icd10[c[:3]].add(str(name))
    positive=defaultdict(set)
    path=find_table(raw_dir,"hosp","diagnoses_icd")
    nread=0
    for df in _chunk4(path,["SUBJECT_ID","HADM_ID","ICD_CODE","ICD_VERSION"],
                      size=300_000,progress=progress,desc="ICD diagnosis source"):
        must={"HADM_ID","ICD_CODE","ICD_VERSION"}
        if not must.issubset(df.columns):
            raise ValueError(f"{path}: missing ICD_CODE or ICD_VERSION")
        for hadm, code, ver in df[["HADM_ID","ICD_CODE","ICD_VERSION"]].itertuples(index=False,name=None):
            if pd.isna(hadm) or pd.isna(code): continue
            c=str(code).strip().upper().replace(".","")
            if str(ver).strip() in {"9","9.0"}:
                hits=icd9.get(c,())
            elif str(ver).strip() in {"10","10.0"}:
                hits=icd10.get(c[:3],())
            else: continue
            if hits: positive[int(hadm)].update(hits)
        nread+=len(df)
    audit["diagnoses_icd_raw_rows"] = nread
    records=[]
    for row in tqdm(cohort.itertuples(index=False),total=len(cohort),
                    desc="Phenotyping ICU samples",unit="stays",dynamic_ncols=True,
                    disable=not progress):
        found=positive.get(int(row.HADM_ID),set())
        records.append({"STAY":row.STAY,**{name:int(name in found) for name in names}})
    pd.DataFrame(records,columns=["STAY",*names]).to_csv(out_dir/"phenotyping.csv",index=False)
    audit["phenotyping_stays"] = len(records)
    audit["phenotyping_concepts"] = len(names)
    return names


def _preselect_mapped_rows(df: pd.DataFrame, itemids: set[str]) -> pd.DataFrame:
    if "ITEMID" not in df:
        raise ValueError("Source event file lacks ITEMID")
    return df.loc[df["ITEMID"].map(shared.norm_id).isin(itemids)].copy()


def make_observations(raw_dir:Path,cohort:pd.DataFrame,obs_mapping:dict,recipes:dict,
                      sink:shared.ParquetSink,size:int,audit:Counter,first_hour:dict,
                      progress:bool):
    valid=set(obs_mapping)
    for domain,name in (("hosp","labevents"),("icu","chartevents")):
        path=find_table(raw_dir,domain,name)
        buf=[]; linked_stays=set(); clean_stays=set(); nread=0
        metrics=_metrics(len(cohort))
        cols=["SUBJECT_ID","HADM_ID","ITEMID","CHARTTIME","VALUE","VALUENUM","VALUEUOM","COMMENTS","STAY_ID"]
        for chunk in _chunk4(path,cols,size=size,progress=progress,desc=name.upper(),sample_metrics=metrics):
            nread+=len(chunk)
            mandatory={"SUBJECT_ID","HADM_ID","ITEMID","CHARTTIME"}
            if not mandatory.issubset(chunk.columns):
                raise ValueError(f"{path}: mandatory fields missing: {sorted(mandatory-set(chunk.columns))}")
            selected=_preselect_mapped_rows(chunk,valid)
            audit[f"{name}_mapped_raw"]+=len(selected)
            if selected.empty: continue
            for col in ("VALUE","VALUENUM","VALUEUOM","COMMENTS"):
                if col not in selected: selected[col]=np.nan
            if "STAY_ID" in selected:
                selected=selected.rename(columns={"STAY_ID":"ICUSTAY_ID"})
            linked=shared.attach_stays(selected,cohort,"CHARTTIME")
            audit[f"{name}_icu_linked"]+=len(linked)
            if linked.empty:continue
            linked_stays.update(linked["STAY"].unique())
            metrics["linked_samples"]=len(linked_stays)
            for raw in linked.to_dict("records"):
                sid=shared.norm_id(raw["ITEMID"])
                fname=obs_mapping[sid]
                recipe=recipes.get(fname)
                if not recipe:
                    audit["observation_unconfigured"]+=1
                    continue
                # Preserve old MIMIC4 fallback: COMMENTS only if VALUE/VALUENUM absent.
                value=raw.get("VALUE")
                valuenum=raw.get("VALUENUM")
                if pd.isna(valuenum) and (pd.isna(value) or str(value).strip()==""):
                    value=raw.get("COMMENTS")
                result=shared.classify_observation(value,valuenum,raw.get("VALUEUOM"),recipe)
                if result is None:
                    audit["observation_invalid_unit_or_value"]+=1
                    continue
                number,unit=result
                hours=float(raw["HOURS"])
                buf.append({"STAY":raw["STAY"],"HOURS":hours,"NAME":fname,
                            "FEATURE_TYPE":recipe.get("feature_type",""),
                            "VALUE":number,"STANDARD_UNIT":unit,
                            "SOURCE_TABLE":name.upper(),"SOURCE_ID":sid})
                clean_stays.add(raw["STAY"])
                first_hour[raw["STAY"]]=min(first_hour.get(raw["STAY"],math.inf),hours)
                shared._flush(sink,buf)
            metrics["clean_samples"]=len(clean_stays)
        sink.write(buf)
        audit[f"{name}_raw_rows"]=nread
        audit[f"{name}_linked_icu_samples"]=len(linked_stays)
        audit[f"{name}_clean_icu_samples"]=len(clean_stays)
        print(f"    {name}: raw {nread:,}, linked {len(linked_stays):,}/{len(cohort):,} "
              f"stays, clean {len(clean_stays):,}/{len(cohort):,} stays",flush=True)


def _record_admin(sink:shared.ParquetSink,buf:list,raw:dict,source:str,source_id:str,
                  result:dict,first_hour:dict,audit:Counter):
    action=result.get("action")
    if action not in {"KEEP_VALUE","KEEP_NAME_ONLY"}:
        audit["medication_dropped_status_or_dose"]+=1
        return False
    hrs=float(raw["HOURS"])
    buf.append({"STAY":raw["STAY"],"HOURS":hrs,
                "NAME":result["standard_name"],"ACTION":action,
                "VALUE":result.get("value") if action=="KEEP_VALUE" else None,
                "UNIT":result.get("unit") if action=="KEEP_VALUE" else None,
                "QUANTITY_TYPE":result.get("quantity_type") if action=="KEEP_VALUE" else None,
                "SOURCE_TABLE":source,"SOURCE_ID":source_id,
                "EVIDENCE":str(result.get("reason",""))})
    audit[f"medication_{action}"]+=1
    first_hour[raw["STAY"]]=min(first_hour.get(raw["STAY"],math.inf),hrs)
    shared._flush(sink,buf)
    return True


def make_medications(raw_dir:Path,cohort:pd.DataFrame,admin_map:dict,medcfg,
                     sink:shared.ParquetSink,size:int,audit:Counter,
                     first_hour:dict,progress:bool):
    """Actual administration only: MIMIC-IV ICU inputevents and hosp/emar.

    EMAR has event_txt=Administered but dose is not in the EMAR header. Unless
    emar_detail is explicitly linked and audited, retain NAME ONLY (the shared
    medication config's safe fallback). INPUTEVENTS supplies dose/rate when safe.
    """
    for domain,name,source,tcol in (("icu","inputevents","INPUTEVENTS","STARTTIME"),
                                    ("hosp","emar","EMAR","CHARTTIME")):
        path=find_table(raw_dir,domain,name)
        buf=[]; linked_stays=set();clean_stays=set();nread=0
        metrics=_metrics(len(cohort))
        itemids={sid for (table,typ,sid),v in admin_map.items()
                 if table=="INPUTEVENTS" and typ=="ITEMID"}
        emar_lookup = defaultdict(set)
        for (table, typ, sid), mapped_name in admin_map.items():
            if table == "EMAR":
                emar_lookup[" ".join(sid.casefold().split())].add(mapped_name)
        med_aliases = set(emar_lookup)
        columns=(["SUBJECT_ID","HADM_ID","STAY_ID","ITEMID","STARTTIME","ENDTIME",
                  "AMOUNT","AMOUNTUOM","RATE","RATEUOM","STATUSDESCRIPTION","ISERROR"]
                 if source=="INPUTEVENTS" else
                 ["SUBJECT_ID","HADM_ID","EMAR_ID","EMAR_SEQ","CHARTTIME",
                  "MEDICATION","EVENT_TXT"])
        for chunk in _chunk4(path,columns,size=size,progress=progress,desc=name.upper(),sample_metrics=metrics):
            nread+=len(chunk)
            mandatory={"SUBJECT_ID","HADM_ID",tcol} | ({"ITEMID"} if source=="INPUTEVENTS" else {"MEDICATION","EVENT_TXT"})
            if not mandatory.issubset(chunk):
                raise ValueError(f"{path}: missing mandatory columns {sorted(mandatory-set(chunk))}")
            if source=="INPUTEVENTS":
                subset=_preselect_mapped_rows(chunk,itemids)
                if "STAY_ID" in subset:subset=subset.rename(columns={"STAY_ID":"ICUSTAY_ID"})
            else:
                mask=chunk["MEDICATION"].fillna("").astype(str).str.strip().str.casefold().str.replace(r"\s+"," ",regex=True).isin(med_aliases)
                subset=chunk.loc[mask & chunk["EVENT_TXT"].fillna("").astype(str).str.strip().str.casefold().eq("administered")].copy()
            audit[f"{name}_mapped_raw"]+=len(subset)
            if subset.empty:continue
            linked=shared.attach_stays(subset,cohort,tcol)
            audit[f"{name}_icu_linked"]+=len(linked)
            if linked.empty:continue
            linked_stays.update(linked["STAY"].unique());metrics["linked_samples"]=len(linked_stays)
            for raw in linked.to_dict("records"):
                result=medcfg.classify_medication_event("MIMIC4",source,raw)
                # Strict consistency: classifier must map to configured standard name.
                if source=="INPUTEVENTS":
                    sid=shared.norm_id(raw["ITEMID"])
                    expected=admin_map.get(("INPUTEVENTS","ITEMID",sid))
                else:
                    sid=str(raw.get("MEDICATION", ""))
                    token=" ".join(sid.casefold().split())
                    expected_set = emar_lookup.get(token, set())
                    expected = next(iter(expected_set)) if len(expected_set) == 1 else None
                if expected is None or result.get("standard_name")!=expected:
                    audit["medication_mapping_inconsistent"]+=1
                    continue
                if _record_admin(sink,buf,raw,source,sid,result,first_hour,audit):
                    clean_stays.add(raw["STAY"])
            metrics["clean_samples"]=len(clean_stays)
        sink.write(buf)
        audit[f"{name}_raw_rows"]=nread
        audit[f"{name}_linked_icu_samples"]=len(linked_stays)
        audit[f"{name}_clean_icu_samples"]=len(clean_stays)
        print(f"    {name}: raw {nread:,}, clean coverage {len(clean_stays):,}/{len(cohort):,} stays",flush=True)


def make_procedures(raw_dir:Path,cohort:pd.DataFrame,proccfg,procmap:dict,
                    event_sink:shared.ParquetSink,continuous_sink:shared.ParquetSink,
                    size:int,audit:Counter,first_hour:dict,progress:bool):
    ids={sid for (db,sid) in procmap if db=="MIMIC4"}
    path=find_table(raw_dir,"icu","procedureevents")
    nread=0;event_buf=[];cont_buf=[];linked_stays=set();clean_stays=set()
    metrics=_metrics(len(cohort))
    for chunk in _chunk4(path,["SUBJECT_ID","HADM_ID","STAY_ID","ITEMID",
                               "STARTTIME","ENDTIME","STATUSDESCRIPTION"],
                         size=size,progress=progress,desc="PROCEDUREEVENTS",sample_metrics=metrics):
        nread+=len(chunk)
        if not {"SUBJECT_ID","HADM_ID","STAY_ID","ITEMID","STARTTIME"}.issubset(chunk):
            raise ValueError(f"{path}: essential procedure columns missing")
        subset=_preselect_mapped_rows(chunk,ids)
        audit["procedure_mapped_raw"]+=len(subset)
        if subset.empty:continue
        subset=subset.rename(columns={"STAY_ID":"ICUSTAY_ID"})
        linked=shared.attach_stays(subset,cohort,"STARTTIME")
        if linked.empty:continue
        linked_stays.update(linked["STAY"].unique());metrics["linked_samples"]=len(linked_stays)
        for raw in linked.to_dict("records"):
            norm=proccfg.normalize_procedure_record(database="MIMIC4",record=raw,mapping=procmap,
                    subject_id=raw["SUBJECT_ID"],stay_id=raw["ICUSTAY_ID_linked"],
                    icu_intime=raw["INTIME"],icu_outtime=raw["OUTTIME"],
                    source_table="procedureevents")
            if norm is None:
                audit["procedure_invalid_status_or_time"]+=1
                continue
            typ=norm["PROCEDURE_TYPE"];h=float(raw["HOURS"])
            end_h=((pd.Timestamp(norm["interval_end"])-raw["INTIME"]).total_seconds()/3600
                   if typ=="CONTINUOUS" else None)
            row={"STAY":raw["STAY"],"HOURS":h,"NAME":norm["NAME"],
                 "PROCEDURE_TYPE":typ,"END_HOURS":end_h,
                 "DURATION_HOURS":norm["duration_hours"] if typ=="CONTINUOUS" else None,
                 "SOURCE_ID":shared.norm_id(raw["ITEMID"])}
            if typ=="CONTINUOUS":
                cont_buf.append(row);shared._flush(continuous_sink,cont_buf)
            else:
                event_buf.append(row);shared._flush(event_sink,event_buf)
            audit[f"procedure_{typ.lower()}_kept"]+=1
            first_hour[raw["STAY"]]=min(first_hour.get(raw["STAY"],math.inf),h)
            clean_stays.add(raw["STAY"])
        metrics["clean_samples"]=len(clean_stays)
    event_sink.write(event_buf);continuous_sink.write(cont_buf)
    audit["procedureevents_raw_rows"]=nread
    audit["procedureevents_linked_icu_samples"]=len(linked_stays)
    audit["procedureevents_clean_icu_samples"]=len(clean_stays)
    print(f"    procedures: raw {nread:,}, clean coverage {len(clean_stays):,}/{len(cohort):,} stays",flush=True)


def _day_only(original:str) -> bool:
    text=str(original).strip()
    return (bool(re.fullmatch(r"\d{4}-\d\d-\d\d",text)) or
            bool(re.fullmatch(r"\d{4}-\d\d-\d\d 00:00:00(?:\.0+)?",text)))


def make_prescriptions(raw_dir:Path,cohort:pd.DataFrame,rxmap:dict,
                       outdir:Path,sink:shared.ParquetSink,size:int,
                       audit:Counter,progress:bool) -> list[str]:
    mapping={sid:name for (tbl,kind,sid),name in rxmap.items()
             if tbl=="PRESCRIPTIONS" and kind=="FORMULARY_DRUG_CD"}
    if len(mapping)!=len(rxmap):
        raise ValueError("MIMIC4 Rx mapping must be PRESCRIPTIONS / FORMULARY_DRUG_CD")
    names=sorted(set(mapping.values()))
    midx={name:j for j,name in enumerate(names)}
    sidx={stay:i for i,stay in enumerate(cohort["STAY"])}
    dense=np.zeros((len(cohort),len(names)),dtype=np.int8)
    st=cohort[["SUBJECT_ID","HADM_ID","STAY","INTIME","OUTTIME"]].copy()
    st["START_DAY"]=st["INTIME"].dt.normalize()
    st["END_DAY"]=st["OUTTIME"].dt.normalize()
    path=find_table(raw_dir,"hosp","prescriptions")
    buf=[];nread=0;linked_stays=set();clean_stays=set();metrics=_metrics(len(cohort))
    for chunk in _chunk4(path,["SUBJECT_ID","HADM_ID","FORMULARY_DRUG_CD",
                               "STARTTIME","STOPTIME"],size=size,progress=progress,
                         dtype={"formulary_drug_cd":str},
                         desc="PRESCRIPTIONS (label only)",sample_metrics=metrics):
        nread+=len(chunk)
        required={"SUBJECT_ID","HADM_ID","FORMULARY_DRUG_CD","STARTTIME"}
        if not required.issubset(chunk.columns):
            raise ValueError(f"{path}: missing Rx columns {sorted(required-set(chunk.columns))}")
        selected=chunk[chunk["FORMULARY_DRUG_CD"].astype(str).str.strip().isin(mapping)].copy()
        audit["rx_mapped_raw"]+=len(selected)
        if selected.empty:continue
        selected["FORMULARY_DRUG_CD"]=selected["FORMULARY_DRUG_CD"].astype(str).str.strip()
        selected["PRECISION"]=np.where(selected["STARTTIME"].map(_day_only),"day","timestamp")
        selected["STARTTIME"]=shared.dt(selected["STARTTIME"])
        selected=selected.dropna(subset=["STARTTIME","SUBJECT_ID","HADM_ID"])
        if selected.empty:continue
        selected["SUBJECT_ID"]=pd.to_numeric(selected["SUBJECT_ID"],errors="coerce")
        selected["HADM_ID"]=pd.to_numeric(selected["HADM_ID"],errors="coerce")
        selected["ROW_KEY"]=np.arange(len(selected),dtype=np.int64)
        joined=selected.merge(st,on=["SUBJECT_ID","HADM_ID"],how="inner")
        if joined.empty:continue
        day_mask=joined["PRECISION"].eq("day")
        day_valid=joined["STARTTIME"].dt.normalize().between(joined["START_DAY"],joined["END_DAY"])
        time_valid=joined["STARTTIME"].between(joined["INTIME"],joined["OUTTIME"])
        joined=joined[(day_mask & day_valid) | (~day_mask & time_valid)].copy()
        if joined.empty:continue
        linked_stays.update(joined["STAY"].unique());metrics["linked_samples"]=len(linked_stays)
        n=joined.groupby("ROW_KEY")["STAY"].transform("nunique")
        audit["rx_ambiguous_rows"]+=int(joined.loc[n>1,"ROW_KEY"].nunique())
        joined=joined[n==1]
        for row in joined.itertuples(index=False):
            name=mapping[row.FORMULARY_DRUG_CD]
            dense[sidx[row.STAY],midx[name]]=1
            clean_stays.add(row.STAY)
            buf.append({"STAY":row.STAY,"NAME":name,
                        "FORMULARY_DRUG_CD":row.FORMULARY_DRUG_CD,
                        "PRESCRIPTION_STARTTIME":shared._iso(row.STARTTIME),
                        "TIME_PRECISION":row.PRECISION})
            shared._flush(sink,buf)
        metrics["clean_samples"]=len(clean_stays)
    sink.write(buf)
    frame=pd.DataFrame(dense,columns=names)
    frame.insert(0,"STAY",cohort["STAY"].values)
    frame.to_csv(outdir/"medication_prescription_binary.csv",index=False)
    audit["prescriptions_raw_rows"]=nread
    audit["rx_positive_stay_drug_pairs"]=int(dense.sum())
    audit["prescriptions_clean_icu_samples"]=len(clean_stays)
    print(f"    Rx: {len(names)} drug classes, {int(dense.sum()):,} positive stay-drug pairs",flush=True)
    return names


def validate_inputs(raw_dir:Path,mapping_dir:Path):
    for domain,name in (("hosp","patients"),("hosp","admissions"),
                        ("icu","icustays"),("hosp","diagnoses_icd"),
                        ("hosp","labevents"),("icu","chartevents"),
                        ("icu","inputevents"),("hosp","emar"),
                        ("icu","procedureevents"),("hosp","prescriptions")):
        find_table(raw_dir,domain,name)
    for fname in ("Mapping_observation.csv","Mapping_medication.csv",
                  "Mapping_medication_label.csv","Mapping_procedure.csv",
                  "unified_feature_config.py","unified_medication_config.py",
                  "procedure_config.py","core_disease_config_icd10.yaml"):
        shared.required_file(mapping_dir,fname)


def run(*,raw_dir:Path,mapping_dir:Path,output_dir:Path,seed:int=42,
        train_ratio:float=.8,split_unit:str="stay",chunk_size:int=300_000,
        sample_rate:float=1.,force:bool=False,progress:bool=True)->None:
    raw_dir,mapping_dir,output_dir=map(Path,(raw_dir,mapping_dir,output_dir))
    validate_inputs(raw_dir,mapping_dir)
    if getattr(shared, "TEMPORAL_POLICY_VERSION", None) != REQUIRED_TEMPORAL_POLICY:
        raise RuntimeError("MIMIC4 requires the matching patched Stage1/mimic3.py. "
                           "Replace BOTH files before rerunning MIMIC4.")
    obs_cfg=shared.load_module(mapping_dir/"unified_feature_config.py","harmoicu_mimic4_obs_config")
    med_cfg=shared.load_module(mapping_dir/"unified_medication_config.py","harmoicu_mimic4_med_config")
    proc_cfg=shared.load_module(mapping_dir/"procedure_config.py","harmoicu_mimic4_proc_config")
    recipes=getattr(obs_cfg,"FEATURE_RECIPES",None)
    if not isinstance(recipes,dict):raise ValueError("unified_feature_config.py must export FEATURE_RECIPES")
    obs_map=_observation_mapping(mapping_dir/"Mapping_observation.csv")
    if set(obs_map.values())-set(recipes):
        raise ValueError(f"Unconfigured observation names: {set(obs_map.values())-set(recipes)}")
    med_map=_store_mapping(mapping_dir/"Mapping_medication.csv","MIMIC4",{"EMAR","INPUTEVENTS"})
    rx_map=_store_mapping(mapping_dir/"Mapping_medication_label.csv","MIMIC4",{"PRESCRIPTIONS"})
    proc_map=proc_cfg.load_mapping(mapping_dir/"Mapping_procedure.csv")
    _verify_med_config(med_map,med_cfg)
    if output_dir.exists() and not force:
        raise RuntimeError(f"Output exists: {output_dir}. Use --force if replacing it")
    temp_dir=output_dir.with_name(output_dir.name+"__INCOMPLETE")
    if temp_dir.exists():
        if not force:
            raise RuntimeError(f"Incomplete prior run exists: {temp_dir}; use --force to restart")
        print(f"[HarmoICU] Removing incomplete output: {temp_dir}",flush=True)
        shutil.rmtree(temp_dir)
    for folder in ("Input","Label","Split","Audit"):
        (temp_dir/folder).mkdir(parents=True,exist_ok=True)
    inputs,labels,split,aud=temp_dir/"Input",temp_dir/"Label",temp_dir/"Split",temp_dir/"Audit"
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
        print("\n[Stage 1/8] Cohort, six static features and random split",flush=True)
        cohort,all_icu=make_cohort(raw_dir,audit,progress)
        if cohort.empty:raise RuntimeError("No eligible MIMIC-IV ICU stays: 18<=AGE<150")
        parts=shared.make_split(cohort,seed=seed,ratio=train_ratio,unit=split_unit)
        parts.to_csv(split/"train_test.csv",index=False)
        for p in ("train","test"):
            parts[parts["PARTITION"]==p].to_csv(split/f"{p}_stays.csv",index=False)
        audit["train_stays"]=int(parts.PARTITION.eq("train").sum())
        audit["test_stays"]=int(parts.PARTITION.eq("test").sum())
        shared.save_input_static(cohort,inputs,aud)
        print(f"    {len(cohort):,} ICU stays: {audit['train_stays']:,} train / {audit['test_stays']:,} test",flush=True)
        print("\n[Stage 2/8] ICD-9 and ICD-10 phenotyping labels",flush=True)
        phenotype_names=make_phenotyping(raw_dir,mapping_dir,cohort,labels,audit,progress)
        print("\n[Stage 3/8] ICU readmission (48h/7d/14d/30d)",flush=True)
        shared.make_readmission(cohort,all_icu,labels,progress=progress)
        first_hour={}
        print("\n[Stage 4/8] Clinical observations; bytes + matched/clean stays",flush=True)
        make_observations(raw_dir,cohort,obs_map,recipes,sinks["observation"],chunk_size,audit,first_hour,progress)
        print("\n[Stage 5/8] Confirmed medication administrations; NOT prescriptions",flush=True)
        make_medications(raw_dir,cohort,med_map,med_cfg,sinks["medication"],chunk_size,audit,first_hour,progress)
        print("\n[Stage 6/8] Finished procedures and exact-duration continuous treatments",flush=True)
        make_procedures(raw_dir,cohort,proc_cfg,proc_map,sinks["procedure_event"],
                        sinks["procedure_continuous"],chunk_size,audit,first_hour,progress)
        print("\n[Stage 7/8] Medication prescription LABELS only",flush=True)
        rx_names=make_prescriptions(raw_dir,cohort,rx_map,labels,sinks["prescription_source"],chunk_size,audit,progress)
        print("\n[Stage 8/8] Mortality 48h, hourly LOS, hourly Decompensation",flush=True)
        shared.build_temporal_labels(cohort,first_hour,labels,sample_rate,audit,sinks["los"],sinks["decomp"],progress=progress)
        for sink in sinks.values():sink.close()
        shared.write_procedure_duration_summary(inputs/"procedure_continuous.parquet",
                                                inputs/"procedure_continuous_duration_by_stay.csv")
        summary={"database":"MIMIC4","raw_dir":str(raw_dir),"mapping_dir":str(mapping_dir),
                 "seed":seed,"train_ratio":train_ratio,"split_unit":split_unit,
                 "chunk_size":chunk_size,"sample_rate_hours":sample_rate,
                  "temporal_label_policy":shared.TEMPORAL_POLICY_VERSION,
                 "age_policy":"anchor_age + (year(ICU intime)-anchor_year); 18 <= AGE < 150",
                 "icu_stay_policy":"distinct stay_id = independent sample; multiple ICU stays per hadm allowed",
                 "phenotyping_icd10_rule":"first three alphanumeric ICD-10 characters; ICD-9 exact normalized matching",
                 "readmission_windows":["48h","7d","14d","30d"],
                 "readmission_limitations":"Observed same-database ICU returns only; no guaranteed external-hospital follow-up",
                 "medication_input_policy":"INPUTEVENTS verified dose/rate; EMAR explicit Administered name-only without emar_detail",
                 "emar_detail_note":"Not joined; avoid unverifiable actual dose. EMAR and ICU INPUTEVENTS can report the same administration.",
                 "medication_label_definition":"PRESCRIPTIONS formulary_drug_cd, retrospective ICU-started orders; not model input",
                 "prescription_midnight_note":"Midnight/date-only treated day-granular, ambiguous same-day multi-stay orders dropped",
                 "split_warning":"Stay split may include same subject in train and test" if split_unit=="stay" else "Patient grouped",
                 "observation_concepts":len(set(obs_map.values())),
                 "phenotype_classes":len(phenotype_names),"prescription_classes":len(rx_names),
                 "parquet_rows":{k:s.total for k,s in sinks.items()},
                 "counts":dict(sorted(audit.items()))}
        (aud/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        with (aud/"counts.csv").open("w",encoding="utf-8-sig",newline="") as file:
            writer=csv.writer(file);writer.writerow(["METRIC","COUNT"])
            writer.writerows(sorted(audit.items()))
        (aud/"README.txt").write_text(
            "HarmoICU | MIMIC4 Stage1\n"
            "Each distinct MIMIC-IV stay_id is independent, including repeated ICU stays per admission.\n"
            "Inputs: static (6 features), observations, verified medication administrations, finished procedures.\n"
            "Labels: mortality_48h, phenotyping, hourly LOS/decompensation, ICU readmission 48h/7d/14d/30d, prescription binary.\n"
            "Split: random 80/20 stay-level, no label-based stratification, seed set by launcher.\n"
            "EMAR inputs require exact event_txt=Administered; without emar_detail they are NAME_ONLY.\n"
            "Rx STARTTIME of 00:00 is treated conservatively as day precision.\n"
            "Discharge-location and procedure recommendation labels intentionally omitted.\n"
            "Outcome metadata in Audit/ must NEVER be used as input.\n",
            encoding="utf-8")
        if output_dir.exists():shutil.rmtree(output_dir)
        temp_dir.rename(output_dir)
        print(f"\n[DONE] MIMIC4 Stage1: {len(cohort):,} stays; "
              f"train {audit['train_stays']:,}, test {audit['test_stays']:,}\n"
              f"[DONE] Output: {output_dir}",flush=True)
    except Exception:
        for sink in sinks.values():
            try:sink.close()
            except Exception:pass
        print(f"[FAILED] Partial files at: {temp_dir}; --force to restart",flush=True)
        raise
