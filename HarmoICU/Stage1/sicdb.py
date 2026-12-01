#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage1 | SICdb (last of eight databases).

Usage (existing launcher): python run_stage1.py --db SICdb [--force]
Input: D:/EHR-data/SICdb/{cases,d_references,laboratory,data_float_h,medication}.csv[.gz]
Output: Stage1data/SICDB/{Input,Label,Split,Audit}

Each SICdb CaseID is an ICU case.  ICUOffset, TimeOfStay, event Offset and
OffsetOfDeath are SECONDS relative to primary MetaVision case admission.
ICU-offset alignment removes pre-ICU surgery records; the resulting length
(TimeOfStay - ICUOffset) is a documented-case-end proxy, not a fully validated
actual ICU discharge timestamp for every case.  HospitalDischargeType is the
hospital mortality source, NOT OffsetOfDeath (one-year all-cause mortality).
Only the ICD10Main primary diagnosis is available from cases.csv; phenotyping
negatives describe absent *primary ICD code*, not verified absence of illness.
SICdb GivenState 2193/2194/2195/2196 decode only to State_0/3/1/2:
these are source medication records with UNKNOWN execution semantics, retained
NAME-ONLY with a detailed provenance string; never treated as verified dose.
Hospital/ICU outcome sources use independently whitelisted German codebooks;
OffsetOfDeath is one-year all-cause follow-up and NEVER proves a death by itself.
No SICdb entries in approved Mapping_procedure or Mapping_medication_label.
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

from . import mimic3 as shared

DB = 'SICDB'
PREFIX = 'SICdb_'
RX_NAMES: list[str] = []
WINDOWS = ((48, '48h'), (168, '7d'), (336, '14d'), (720, '30d'))


def txt(x: Any) -> str:
    if x is None:
        return ''
    try:
        if pd.isna(x):
            return ''
    except (TypeError, ValueError):
        pass
    s = str(x).strip()
    return '' if s.casefold() in ('nan', 'none', 'null', '<na>') else s


def key(x: Any) -> str:
    return ' '.join(txt(x).casefold().split())


def ident(x: Any) -> str:
    return shared.norm_id(x)


def val(x: Any) -> float | None:
    return shared.n_value(x)


def metric(n: int) -> dict:
    return {'total_samples': n, 'linked_samples': 0, 'clean_samples': 0}


def getfile(root: Path, stem: str, *, required: bool = True) -> Path | None:
    for ext in ('.csv', '.csv.gz'):
        p = root / (stem + ext)
        if p.is_file():
            return p
    if required:
        raise FileNotFoundError(f'SICdb missing {stem}.csv or {stem}.csv.gz under {root}')
    return None


def load_small(path: Path, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> pd.DataFrame:
    names = {str(x).strip().upper(): x for x in pd.read_csv(path, nrows=0).columns}
    missing = set(required) - set(names)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    usecols = {names[x] for x in (*required, *optional) if x in names}
    df = pd.read_csv(path, usecols=lambda x: x in usecols, dtype=str, low_memory=False)
    df.columns = df.columns.str.strip().str.upper()
    for c in optional:
        if c not in df:
            df[c] = np.nan
    return df


def chunks(path: Path, required: tuple[str, ...], optional: tuple[str, ...],
           *, size: int, progress: bool, metrics: dict | None = None):
    cols = {str(x).strip().upper(): x for x in pd.read_csv(path, nrows=0).columns}
    if not set(required).issubset(cols):
        raise ValueError(f'{path}: missing columns {sorted(set(required) - set(cols))}')
    use = [cols[x] for x in (*required, *optional) if x in cols]
    for df in shared._chunk_read(path, size=size, usecols=use, dtype=str,
                                 progress_label=path.name, progress=progress,
                                 sample_metrics=metrics):
        df.columns = df.columns.str.strip().str.upper()
        yield df


def load_refs(path: Path) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    df = load_small(path, ('REFERENCEGLOBALID', 'REFERENCEVALUE', 'REFERENCENAME'),
                    ('REFERENCEUNIT',))
    by_id: dict[str, dict] = {}
    by_value: dict[str, list[dict]] = defaultdict(list)
    for r in df.to_dict('records'):
        sid = ident(r['REFERENCEGLOBALID'])
        if not sid:
            continue
        ref = {'id': sid, 'name': txt(r['REFERENCEVALUE']),
               'family': txt(r['REFERENCENAME']), 'unit': txt(r['REFERENCEUNIT'])}
        by_id[sid] = ref
        by_value[key(ref['name'])].append(ref)
    return by_id, by_value


def decode(raw: Any, references: dict[str, dict]) -> str:
    code = ident(raw)
    if code in references:
        return txt(references[code]['name'])
    return txt(raw) if code and not code.isdigit() else ''


def sex(raw: Any, refs: dict) -> str:
    x = key(decode(raw, refs))
    if x in ('male', 'm', 'männlich', 'mann', 'masculine'):
        return 'MALE'
    if x in ('female', 'f', 'w', 'weiblich', 'frau', 'feminine'):
        return 'FEMALE'
    return 'UNKNOWN'


def normalize_kind(raw: Any, refs: dict) -> str:
    text = key(decode(raw, refs))
    if not text or text in {'unknown', 'other', 'not available', 'nan'}:
        return 'UNKNOWN'
    return text.upper().replace(' ', '_')[:100]


# SICdb d_references evidence verified against the user's full source audit.
# Do NOT infer outcomes from generic keywords or from OffsetOfDeath alone.
HOSPITAL_OUTCOMES = {
    '3130': ('Sterbefall', 1),
    '3129': ('Entlassung aus dem Krankenhaus', 0),
    '3131': ('Transfer in ein anderes Krankenhaus', 0),
    '3132': ('Entlassung gegen Revers', 0),
}
ICU_OUTCOMES = {
    '2215': ('verstorben', 1),
    '2202': ('lebend', 0),
}
# d_references identifies these codes as DrugGivenState, but does not say
# whether they represent administration, validation, discontinuation or an
# order. Keep a name-only *source record*, never claim actual given dose.
SICDB_GIVEN_STATES = {
    '2193': 'State_0',
    '2194': 'State_3',
    '2195': 'State_1',
    '2196': 'State_2',
}


def verified_reference_codebook(refs: dict, book: dict, family: str, audit: Counter,
                                *, require_all: bool = False) -> None:
    for code, (expected, _) in book.items():
        ref = refs.get(code)
        if ref is None:
            audit[f'{family}_missing_reference_{code}'] += 1
            if require_all:
                raise ValueError(f'SICdb missing critical reference {code} ({expected})')
            continue
        if key(ref['name']) != key(expected):
            raise ValueError(f'SICdb d_references unexpected meaning for {code}: '
                             f'{ref["name"]!r}; expected {expected!r}')


def coded_outcome(raw: Any, refs: dict, book: dict) -> float:
    code = ident(raw)
    if code not in book:
        return np.nan
    expected, result = book[code]
    ref = refs.get(code)
    # Fail closed: a numeric identifier cannot be interpreted without proof
    # that its d_references name matches the audited clinical meaning.
    if ref is None or key(ref['name']) != key(expected):
        return np.nan
    return float(result)


def medication_state_code(raw: Any, refs: dict) -> tuple[str, str] | None:
    code = ident(raw)
    expected = SICDB_GIVEN_STATES.get(code)
    ref = refs.get(code)
    if expected is None or ref is None or key(ref['name']) != key(expected):
        return None
    if key(ref.get('family')) != 'druggivenstate':
        return None
    return code, expected


def positive_number(raw: Any) -> bool:
    value = val(raw)
    return value is not None and math.isfinite(value) and value > 0


def cohort(raw_dir: Path, refs: dict, audit: Counter, progress: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = load_small(getfile(raw_dir, 'cases'),
        ('CASEID', 'PATIENTID', 'AGEONADMISSION', 'TIMEOFSTAY'),
        ('SEX', 'ICUOFFSET', 'OFFSETOFDEATH', 'HOSPITALDISCHARGETYPE',
         'DISCHARGESTATE', 'HOSPITALDISCHARGEDAY', 'HOSPITALSTAYDAYS',
         'HOSPITALUNIT', 'REFERRINGUNIT', 'ADMISSIONURGENCY', 'SURGICALADMISSIONTYPE',
         'ICD10MAIN', 'OFFSETAFTERFIRSTADMISSION', 'ADMISSIONYEAR',
         'WEIGHTONADMISSION', 'HEIGHTONADMISSION', 'ESTIMATEDSURVIVALOBSERVATIONTIME'))
    audit['cases_raw_rows'] = len(cases)
    for col in ('CASEID', 'PATIENTID', 'AGEONADMISSION', 'TIMEOFSTAY',
                'ICUOFFSET', 'OFFSETOFDEATH', 'OFFSETAFTERFIRSTADMISSION',
                'HOSPITALDISCHARGEDAY', 'HOSPITALSTAYDAYS'):
        cases[col] = pd.to_numeric(cases[col], errors='coerce')
    cases = cases.dropna(subset=('CASEID', 'PATIENTID', 'TIMEOFSTAY'))
    cases = cases[(cases.TIMEOFSTAY > 0) & cases.CASEID.ge(0)].copy()
    cases = cases.drop_duplicates(subset=('CASEID',))
    cases['CASEID'] = cases.CASEID.astype('int64')
    cases['PATIENTID'] = cases.PATIENTID.astype('int64')
    # A missing ICUOffset cannot be imputed as zero: the case may include surgery.
    bad_offset = (cases.ICUOFFSET.isna() | cases.ICUOFFSET.lt(0) |
                  cases.ICUOFFSET.ge(cases.TIMEOFSTAY))
    audit['excluded_missing_or_invalid_icuoffset'] = int(bad_offset.sum())
    cases = cases.loc[~bad_offset].copy()
    cases['LOS_HOURS'] = (cases.TIMEOFSTAY - cases.ICUOFFSET) / 3600.0
    cases['AGE'] = cases.AGEONADMISSION
    audit['excluded_age'] = int((~cases.AGE.ge(18) | ~cases.AGE.lt(150)).sum())
    cases = cases[cases.AGE.ge(18) & cases.AGE.lt(150)].copy()
    if cases.empty:
        return cases, cases
    cases['STAY'] = PREFIX + cases.CASEID.astype(str)
    cases['SUBJECT_ID'] = cases.PATIENTID
    # SICdb has one case per ICU admission, but cannot assume a CASEID is a
    # separate distinct HADM_ID when multiple cases belong to one hospital stay.
    cases['HADM_ID'] = cases.CASEID
    cases['ICUSTAY_ID'] = cases.CASEID
    cases['GENDER'] = cases.SEX.map(lambda s: sex(s, refs))
    cases['RACE_ETHNICITY'] = 'UNKNOWN'
    cases['ADMISSION_TYPE'] = cases.ADMISSIONURGENCY.map(lambda s: normalize_kind(s, refs))
    cases['ICU_TYPE'] = cases.HOSPITALUNIT.map(lambda s: normalize_kind(s, refs))
    # The last HospitalUnit in SICdb is NOT necessarily the original ICU.
    audit['static_icu_type_last_unit_not_initial_icu'] = len(cases)
    cases['START_SEC'] = cases.OFFSETAFTERFIRSTADMISSION
    cases['END_SEC'] = cases.START_SEC + cases.TIMEOFSTAY
    cases['ICU_START_SEC'] = cases.START_SEC + cases.ICUOFFSET
    # Rank repeat ICU admissions only when EVERY admission of a patient has
    # trustworthy relative offsets; otherwise do not invent history counts.
    cases['PRIOR_ICU_STAYS'] = np.nan
    by_patient = cases.groupby('SUBJECT_ID', sort=False)
    with tqdm(total=len(cases), desc='Cohort ICU samples', unit='stays',
              disable=not progress, dynamic_ncols=True) as bar:
        for _, group in by_patient:
            if len(group) == 1:
                # Only offset==0 proves this is the first observed SICdb case;
                # positive or missing offset does not prove no previous stay.
                first_offset = group.START_SEC.iloc[0]
                if pd.notna(first_offset) and first_offset == 0:
                    cases.loc[group.index, 'PRIOR_ICU_STAYS'] = 0
            elif group.START_SEC.notna().all() and group.START_SEC.ge(0).all() and group.START_SEC.nunique() == len(group):
                ranks = group.START_SEC.rank(method='min') - 1
                cases.loc[group.index, 'PRIOR_ICU_STAYS'] = ranks
            bar.update(len(group))
    audit['prior_icu_unknown'] = int(cases.PRIOR_ICU_STAYS.isna().sum())
    cases['DEATH_HOURS'] = (cases.OFFSETOFDEATH - cases.ICUOFFSET) / 3600.0
    verified_reference_codebook(refs, HOSPITAL_OUTCOMES, 'hospital_outcome', audit)
    verified_reference_codebook(refs, ICU_OUTCOMES, 'icu_outcome', audit)
    cases['RAW_HOSPITAL_MORTALITY'] = cases.HOSPITALDISCHARGETYPE.map(
        lambda x: coded_outcome(x, refs, HOSPITAL_OUTCOMES))
    cases['RAW_ICU_MORTALITY'] = cases.DISCHARGESTATE.map(
        lambda x: coded_outcome(x, refs, ICU_OUTCOMES))

    # OffsetOfDeath denotes all-cause death at a one-year horizon; it is NOT
    # proof of death in this ICU or hospital. It is used as a *conflict clue*
    # and as a TIMESTAMP only when both hospital and ICU death statuses agree.
    death_in_icu = cases.DEATH_HOURS.ge(0) & cases.DEATH_HOURS.le(cases.LOS_HOURS)
    hosp_dead = cases.RAW_HOSPITAL_MORTALITY.eq(1)
    hosp_alive = cases.RAW_HOSPITAL_MORTALITY.eq(0)
    icu_dead = cases.RAW_ICU_MORTALITY.eq(1)
    icu_alive = cases.RAW_ICU_MORTALITY.eq(0)

    # Both outcomes cannot disagree if ICU discharge is recorded as dead but
    # hospital discharge is recorded as alive. Hospital death and ICU survival
    # CAN coexist (the person could die in a ward after leaving the ICU).
    impossible_status_pair = icu_dead & hosp_alive
    # A death timestamp within the current case contradicts a recorded alive
    # hospital discharge or alive ICU discharge. Mark the affected outcome
    # unknown rather than rescuing it with the one-year timestamp.
    hospital_clock_conflict = hosp_alive & death_in_icu
    icu_clock_conflict = icu_alive & death_in_icu
    cases['IN_HOSPITAL_MORTALITY'] = cases.RAW_HOSPITAL_MORTALITY.copy()
    cases['IN_ICU_MORTALITY'] = cases.RAW_ICU_MORTALITY.copy()
    cases.loc[impossible_status_pair | hospital_clock_conflict,
              'IN_HOSPITAL_MORTALITY'] = np.nan
    cases.loc[impossible_status_pair | icu_clock_conflict,
              'IN_ICU_MORTALITY'] = np.nan

    # ICU outcome cannot be inferred simply because hospital outcome is known.
    # Require both independent death sources and a death offset inside the
    # current ICU case before using time in the hourly 24h task.
    cases['DEATH_TIME_TRUSTED_ICU'] = (
        cases.IN_HOSPITAL_MORTALITY.eq(1)
        & cases.IN_ICU_MORTALITY.eq(1)
        & death_in_icu
    )
    cases['DEATH_STATUS_CONFLICT'] = (
        impossible_status_pair | hospital_clock_conflict | icu_clock_conflict
    )
    audit['hospital_death_conflict'] = int((impossible_status_pair | hospital_clock_conflict).sum())
    audit['icu_death_conflict'] = int((impossible_status_pair | icu_clock_conflict).sum())
    audit['hospital_icu_status_impossible_pair'] = int(impossible_status_pair.sum())
    audit['hospital_alive_death_offset_inside_icu'] = int(hospital_clock_conflict.sum())
    audit['icu_alive_death_offset_inside_icu'] = int(icu_clock_conflict.sum())
    audit['hospital_mortality_known_death'] = int(cases.IN_HOSPITAL_MORTALITY.eq(1).sum())
    audit['hospital_mortality_known_alive'] = int(cases.IN_HOSPITAL_MORTALITY.eq(0).sum())
    audit['hospital_mortality_unknown'] = int(cases.IN_HOSPITAL_MORTALITY.isna().sum())
    audit['icu_mortality_known_death'] = int(cases.IN_ICU_MORTALITY.eq(1).sum())
    audit['icu_mortality_known_alive'] = int(cases.IN_ICU_MORTALITY.eq(0).sum())
    audit['icu_mortality_unknown'] = int(cases.IN_ICU_MORTALITY.isna().sum())
    audit['icu_death_with_trusted_timestamp'] = int(cases.DEATH_TIME_TRUSTED_ICU.sum())
    audit['icu_death_without_trusted_timestamp'] = int(
        (cases.IN_ICU_MORTALITY.eq(1) & ~cases.DEATH_TIME_TRUSTED_ICU).sum())
    audit['static_gender_unknown'] = int(cases.GENDER.eq('UNKNOWN').sum())
    audit['static_admission_type_unknown'] = int(cases.ADMISSION_TYPE.eq('UNKNOWN').sum())
    audit['static_icu_type_unknown'] = int(cases.ICU_TYPE.eq('UNKNOWN').sum())
    audit['cohort_stays'] = len(cases)
    audit['cohort_patients'] = int(cases.SUBJECT_ID.nunique())
    cases = cases.sort_values(['SUBJECT_ID', 'START_SEC', 'CASEID'], na_position='last').reset_index(drop=True)
    # Save full unfiltered cases for readmission only if they have valid ICUOffset
    # and TimeOfStay; age-excluded cases can't be followed as input but can serve
    # as known future admissions.  This conservative code uses age-eligible cases.
    return cases, cases.copy()


def obsmap(path: Path, by_val: dict[str, list[dict]], recipes: dict) -> tuple[dict[str, dict], list[dict]]:
    """Map (source table, ID) to a validated concept+source unit; never guess."""
    out: dict[str, dict] = {'LABORATORY': {}, 'DATA_FLOAT_H': {}, 'CASES': {}}
    problems = []
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'UMLS_Name', 'SICdb_IDs'}.issubset(reader.fieldnames or []):
            raise ValueError('Mapping_observation.csv must include UMLS_Name,SICdb_IDs')
        for row in reader:
            name = txt(row['UMLS_Name'])
            if not name or not txt(row['SICdb_IDs']):
                continue
            if name not in recipes:
                raise ValueError(f'SICdb mapping concept not in FEATURE_RECIPES: {name}')
            for token in txt(row['SICdb_IDs']).split('|'):
                token = token.strip()
                if ':' not in token:
                    problems.append({'NAME':name,'SOURCE':token,'REASON':'missing_table_prefix'});continue
                tab, rawname = token.split(':', 1)
                tab = tab.strip().upper();rawname=rawname.strip()
                if tab == 'CASES':
                    if rawname in out['CASES'] and out['CASES'][rawname]!=name:
                        raise ValueError(f'SICdb case observation conflict: {rawname}')
                    out['CASES'][rawname] = name
                    continue
                if tab not in ('LABORATORY', 'DATA_FLOAT_H'):
                    problems.append({'NAME':name,'SOURCE':token,'REASON':'unapproved_table'});continue
                refs = by_val.get(key(rawname), [])
                # Require d_references family compatible with target source.
                if tab == 'LABORATORY':
                    refs = [x for x in refs if 'lab' in key(x['family'])]
                else:
                    refs = [x for x in refs if any(t in key(x['family']) for t in
                            ('float','signal','vital','monitor','data')) and 'lab' not in key(x['family'])]
                if not refs:
                    problems.append({'NAME':name,'SOURCE':token,'REASON':'reference_not_found_or_wrong_family'});continue
                for ref in refs:
                    sid = ref['id']
                    valnew = {'name':name,'unit':ref['unit'],'source':rawname}
                    if sid in out[tab] and out[tab][sid]['name'] != name:
                        problems.append({'NAME':name,'SOURCE':token,'REASON':'source_id_maps_to_multiple_concepts'});continue
                    out[tab][sid] = valnew
    return out, problems


def medmap(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            name = txt(row['STANDARD_NAME'])
            for entry in json.loads(row.get('SICdb_SOURCE_IDENTIFIERS') or '[]'):
                if str(entry.get('source_table','')).upper() != 'MEDICATION':
                    raise ValueError(f'SICdb invalid medication source {entry}')
                if str(entry.get('id_type','')).upper() != 'DRUGID':
                    raise ValueError(f'SICdb invalid medication id_type {entry}')
                sid = ident(entry.get('source_id'))
                if sid in result and result[sid] != name:
                    raise ValueError(f'Duplicate SICdb DrugID {sid}: {name}/{result[sid]}')
                result[sid] = name
    return result


def save_sicdb_static(cohort: pd.DataFrame, input_dir: Path, audit_dir: Path) -> None:
    # Case relative offsets are NOT absolute pandas timestamps. Do not fabricate them.
    fields = ['STAY','AGE','GENDER','RACE_ETHNICITY','ADMISSION_TYPE','ICU_TYPE','PRIOR_ICU_STAYS']
    cohort[fields].to_csv(input_dir/'static.csv', index=False)
    # IDs, ICD, raw death and future outcomes are AUDIT ONLY, never inputs.
    metadata = ['STAY','SUBJECT_ID','HADM_ID','ICUSTAY_ID','CASEID','PATIENTID',
                'ICUOFFSET','TIMEOFSTAY','LOS_HOURS','OFFSETAFTERFIRSTADMISSION',
                'OFFSETOFDEATH','DEATH_HOURS','IN_HOSPITAL_MORTALITY',
                'IN_ICU_MORTALITY','RAW_HOSPITAL_MORTALITY','RAW_ICU_MORTALITY',
                'DEATH_STATUS_CONFLICT','DEATH_TIME_TRUSTED_ICU','ICD10MAIN','HOSPITALDISCHARGETYPE',
                'DISCHARGESTATE']
    cohort[metadata].to_csv(audit_dir/'cohort_metadata_NOT_INPUT.csv', index=False)


def unavailable_prescription_labels(cohort: pd.DataFrame, mapping_dir: Path,
                                    label_dir: Path, audit: Counter) -> int:
    with (mapping_dir/'Mapping_medication_label.csv').open(encoding='utf-8-sig',newline='') as f:
        names = sorted({txt(r.get('STANDARD_NAME')) for r in csv.DictReader(f)
                        if txt(r.get('STANDARD_NAME'))})
    with (label_dir/'medication_prescription_binary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['STAY']+names)
        for stay in cohort.STAY:
            wr.writerow([stay]+['']*len(names))
    audit['prescription_classes_unavailable'] = len(names)
    return len(names)


def readmission(cohort: pd.DataFrame, all_icu: pd.DataFrame, label_dir: Path,
                audit: Counter, progress: bool):
    byp = {pid: g.sort_values('ICU_START_SEC') for pid, g in all_icu.groupby('SUBJECT_ID')}
    rows=[]
    for r in tqdm(cohort.itertuples(index=False), total=len(cohort),
                  desc='Readmission ICU samples', unit='stays', disable=not progress, dynamic_ncols=True):
        next_case=None; delta=None
        history = byp[r.SUBJECT_ID]
        if pd.notna(r.END_SEC) and history.START_SEC.notna().all():
            later=history[(history.CASEID.ne(r.CASEID)) & history.ICU_START_SEC.ge(r.END_SEC)]
            if not later.empty:
                next_case=later.iloc[0]
                delta=(float(next_case.ICU_START_SEC)-float(r.END_SEC))/3600.
        eligible = bool(r.IN_ICU_MORTALITY == 0 or r.IN_HOSPITAL_MORTALITY == 0)
        # Unknown survival is a competing-outcome uncertainty, not eligibility.
        row={'STAY':r.STAY,'ICUSTAY_ID':r.CASEID,
             'ELIGIBLE':int(eligible),
             'NEXT_ICUSTAY_ID':int(next_case.CASEID) if next_case is not None else '',
             'NEXT_HADM_ID':'',  # actual hospital admission ID not available in SICdb
             'SAME_HADM_NEXT_ICU':'',  # SICdb does not expose real hospital admission linkage
             'HOURS_TO_NEXT_ICU':round(delta,4) if delta is not None else ''}
        for h, suffix in WINDOWS:
            # Negative follow-up is NOT established by absence of another case.
            row['READMISSION_'+suffix] = (int(delta<=h) if eligible and delta is not None else
                                          ('' if eligible else ''))
        rows.append(row)
    pd.DataFrame(rows).to_csv(label_dir/'icu_readmission.csv',index=False)
    audit['readmission_positive_stays_30d'] = sum(x['READMISSION_30d']==1 for x in rows)
    audit['readmission_unknown_stays_30d'] = sum(x['READMISSION_30d']=='' for x in rows)


def phenotypes(cohort: pd.DataFrame, mapping_dir: Path, label_dir: Path, audit: Counter,
               progress: bool) -> list[str]:
    with (mapping_dir/'core_disease_config_icd10.yaml').open(encoding='utf-8') as f:
        cfg=yaml.safe_load(f)
    names=[];index=defaultdict(set)
    for disease, item in cfg.items():
        if not isinstance(item,dict) or item.get('use_in_benchmark',True) is False:
            continue
        names.append(str(disease))
        for code in item.get('icd10_codes',[]) or []:
            code=re.sub(r'[.\s]','',txt(code).upper())
            if len(code)>=3:index[code[:3]].add(str(disease))
    rows=[];missing=0
    for r in tqdm(cohort.itertuples(index=False), total=len(cohort),
                  desc='Phenotyping ICU samples',unit='stays',disable=not progress,dynamic_ncols=True):
        code=re.sub(r'[.\s]','',txt(r.ICD10MAIN).upper())
        if len(code)<3:
            missing+=1
            rows.append({'STAY':r.STAY,**{n:np.nan for n in names}})
        else:
            hits=index.get(code[:3],set())
            rows.append({'STAY':r.STAY,**{n:int(n in hits) for n in names}})
    pd.DataFrame(rows,columns=['STAY',*names]).to_csv(label_dir/'phenotyping.csv',index=False)
    audit['phenotype_missing_primary_ICD'] = missing
    audit['phenotype_primary_only_positive_stays'] = sum(any(x.get(n)==1 for n in names) for x in rows)
    audit['phenotype_classes'] = len(names)
    return names


def extract_observations(raw_dir:Path,cohort:pd.DataFrame,lookup:dict,recipes:dict,
                         refs:dict, sink:shared.ParquetSink,size:int,audit:Counter,
                         first_hour:dict,progress:bool):
    by_case=cohort.set_index('CASEID')[['STAY','ICUOFFSET','TIMEOFSTAY','LOS_HOURS']]
    seen=set();clean=set();buf=[]
    for table, col_id, col_value in (('LABORATORY', 'LABORATORYID', 'LABORATORYVALUE'),
                                     ('DATA_FLOAT_H', 'DATAID', 'VAL')):
        mp=lookup[table]
        if not mp:
            continue
        path=getfile(raw_dir,table.lower())
        header={str(c).strip().upper():c for c in pd.read_csv(path,nrows=0).columns}
        # The SICdb documentation contains both LaboratoryID and DrugID naming;
        # use the actually present ID column rather than assuming its spelling.
        if table=='LABORATORY' and 'LABORATORYID' not in header and 'DRUGID' in header:
            col_id='DRUGID'
        counters=metric(len(cohort));total_raw=0
        for chunk in chunks(path,('CASEID','OFFSET',col_id,col_value),(),size=size,
                            progress=progress,metrics=counters):
            total_raw+=len(chunk)
            sub=chunk.loc[chunk[col_id].map(ident).isin(mp)].copy()
            audit[table.lower()+'_mapped_raw']+=len(sub)
            if sub.empty:continue
            sub['CASEID']=pd.to_numeric(sub.CASEID,errors='coerce')
            sub=sub.dropna(subset=['CASEID'])
            sub['CASEID']=sub.CASEID.astype('int64')
            sub=sub[sub.CASEID.isin(by_case.index)]
            if sub.empty:continue
            sub=sub.join(by_case,on='CASEID')
            sub['HOURS']=(pd.to_numeric(sub.OFFSET,errors='coerce')-sub.ICUOFFSET)/3600.0
            sub=sub[sub.HOURS.between(0,sub.LOS_HOURS,inclusive='both')].copy()
            if sub.empty:continue
            seen.update(sub.STAY.unique());counters['linked_samples']=len(seen)
            for record in sub.to_dict('records'):
                sid=ident(record[col_id]);target=mp[sid]
                recipe=recipes[target['name']]
                out=shared.classify_observation(record[col_value],record[col_value],target['unit'],recipe)
                if out is None:
                    audit['observation_cleaning_rejected']+=1;continue
                value,unit=out
                h=float(round(record['HOURS'],4));stay=record['STAY']
                buf.append({'STAY':stay,'HOURS':h,'NAME':target['name'],
                            'FEATURE_TYPE':recipe['feature_type'],'VALUE':float(value),
                            'STANDARD_UNIT':unit,'SOURCE_TABLE':table,'SOURCE_ID':sid})
                first_hour[stay]=min(first_hour.get(stay,math.inf),h)
                clean.add(stay);audit['observations_kept']+=1
                shared._flush(sink,buf)
            counters['clean_samples']=len(clean)
        audit[table.lower()+'_raw_rows']=total_raw
        print(f'    {table}: {audit[table.lower()+"_mapped_raw"]:,} mapped raw; '
              f'{len(clean):,}/{len(cohort):,} ICU samples have cleaned observations',flush=True)
    sink.write(buf)
    audit['observation_covered_stays']=len(clean)


def extract_medications(raw_dir:Path,cohort:pd.DataFrame,med_lookup:dict,med_cfg,
                        refs:dict,sink:shared.ParquetSink,size:int,audit:Counter,
                        first_hour:dict,progress:bool):
    """Preserve mapped SICdb MEDICATION source records with provenance.

    SICdb's GivenState codes translate only to State_0..3. The generic shared
    medication classifier rejects those codes (correctly for a claim of
    *verified administration*). This SICdb-specific branch instead retains
    name-only SOURCE RECORDS with a clear uncertainty marker, never a dose or
    an independently verified administered flag. Unrecognized/invalid statuses
    fail closed, and neither dose values nor units are inferred.
    """
    by_case=cohort.set_index('CASEID')[['STAY','ICUOFFSET','TIMEOFSTAY','LOS_HOURS']]
    path=getfile(raw_dir,'medication')
    counters=metric(len(cohort));buf=[];linked=set();clean=set();total=0
    for frame in chunks(path,('CASEID','DRUGID','OFFSET','AMOUNT','GIVENSTATE'),
                        ('AMOUNTPERMINUTE','OFFSETDRUGEND','ISSINGLEDOSE'),
                        size=size,progress=progress,metrics=counters):
        total+=len(frame)
        frame=frame[frame.DRUGID.map(ident).isin(med_lookup)].copy()
        audit['medication_mapped_raw']+=len(frame)
        if frame.empty:continue
        frame['CASEID']=pd.to_numeric(frame.CASEID,errors='coerce')
        frame=frame.dropna(subset=['CASEID']);frame['CASEID']=frame.CASEID.astype('int64')
        frame=frame[frame.CASEID.isin(by_case.index)]
        if frame.empty:continue
        frame=frame.join(by_case,on='CASEID')
        frame['HOURS']=(pd.to_numeric(frame.OFFSET,errors='coerce')-frame.ICUOFFSET)/3600.0
        frame=frame[frame.HOURS.between(0,frame.LOS_HOURS,inclusive='both')].copy()
        if frame.empty:continue
        linked.update(frame.STAY.unique());counters['linked_samples']=len(linked)
        audit['medication_mapped_inside_icu']+=len(frame)
        for r in frame.to_dict('records'):
            sid=ident(r['DRUGID'])
            # Keep exact supplied Mapping and unified Config in agreement, but
            # intentionally bypass its generic *verified-administration* gate.
            name=med_lookup[sid]
            if med_cfg.SOURCE_MAPPING.get(('SICDB','MEDICATION','DRUGID',sid)) != name:
                audit['med_config_mapping_conflict']+=1
                raise ValueError(f'SICdb DrugID {sid} mapping/config disagreement')
            state=medication_state_code(r['GIVENSTATE'],refs)
            if state is None:
                audit['medication_rejected_unknown_givenstate']+=1
                continue
            code, decoded=state
            if not (positive_number(r['AMOUNT']) or positive_number(r.get('AMOUNTPERMINUTE'))):
                audit['medication_rejected_no_positive_quantity_or_rate']+=1
                continue
            h=round(float(r['HOURS']),4);stay=r['STAY']
            # State is only a source enumeration; never claim validated dose.
            evidence=(f'SICDB_MEDICATION_SOURCE_RECORD;GivenState_ID={code};'
                      f'GivenState={decoded};execution_unverified;dose_unverified')
            buf.append({'STAY':stay,'HOURS':h,'NAME':name,
                        'ACTION':'KEEP_NAME_ONLY','VALUE':None,
                        'UNIT':None,'QUANTITY_TYPE':None,
                        'SOURCE_TABLE':'MEDICATION','SOURCE_ID':sid,
                        'EVIDENCE':evidence})
            clean.add(stay)
            # An unverified administration state must NOT be the sole evidence
            # that observations existed before the mortality landmark.
            audit['medication_kept_name_only']+=1
            audit[f'medication_state_{code}_kept']+=1
            shared._flush(sink,buf)
        counters['clean_samples']=len(clean)
    sink.write(buf)
    audit['medication_raw_rows']=total
    audit['medication_kept']=audit['medication_kept_name_only']
    audit['medication_covered_stays']=len(clean)
    print(f'    MEDICATION: {audit["medication_kept"]:,} mapped name-only source records; '
          f'{len(clean):,}/{len(cohort):,} ICU samples (delivery/dose unverified)',flush=True)
    if audit['medication_mapped_inside_icu'] and not audit['medication_kept']:
        raise RuntimeError('SICdb medication still zero after mapped ICU records; '
                           'inspect GivenState and d_references before exporting')


def temporal(cohort:pd.DataFrame,first_hour:dict,label_dir:Path,sample_rate:float,
             sink_los:shared.ParquetSink,sink_decomp:shared.ParquetSink,
             audit:Counter,progress:bool):
    """48h hospital mortality, ICU-case-end LOS, next-24h ICU death.

    Critical SICdb policy (time-boundary repair):
      - Never predict at/after a corroborated ICU death time. The CASE may remain
        open administratively, but that does not imply a living patient.
      - A 24h ICU-death positive requires death STRICTLY AFTER t and <= t+24h.
      - A negative requires full 24h observable ICU-case horizon, and either
        explicit reliable ICU survival or corroborated death after that horizon.
      - Missing/short-horizon decomp outcomes are NOT exported as negatives.
      - LOS target keeps its documented CASE-END proxy definition unchanged.
    """
    if sample_rate <= 0:
        raise ValueError('sample_rate must be > 0')
    mort=[];los=[];decomp=[]
    clock_eps=1e-5  # 0.036 seconds; match output-audit tolerance
    audit['decomp_after_death_skipped']=0  # legacy counter: none after LOS filtering
    audit['temporal_postdeath_points_excluded']=0
    audit['decomp_unknown_points']=0
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),
                  desc='LOS/decomp ICU samples',unit='stays',disable=not progress,dynamic_ncols=True):
        duration=float(r.LOS_HOURS)
        first=first_hour.get(r.STAY,math.inf)
        if duration>=48 and first<=48:
            # Preserve the established 48h hospital-mortality task unchanged.
            if (pd.notna(r.IN_HOSPITAL_MORTALITY) and r.IN_HOSPITAL_MORTALITY==1
                and pd.notna(r.DEATH_HOURS) and 0<=r.DEATH_HOURS<=min(48.,duration)):
                audit['mortality_48h_possible_early_death_excluded']+=1
                if bool(r.DEATH_TIME_TRUSTED_ICU):
                    audit['mortality_48h_trusted_early_death_excluded']+=1
            else:
                mort.append({'STAY':r.STAY,'PERIOD_LENGTH_HOURS':48.0,
                             'Y_TRUE':float(r.IN_HOSPITAL_MORTALITY)
                             if pd.notna(r.IN_HOSPITAL_MORTALITY) else np.nan})
        if not math.isfinite(first):
            audit['stay_without_any_input_event']+=1
            continue
        dh=(float(r.DEATH_HOURS) if bool(r.DEATH_TIME_TRUSTED_ICU) else None)
        if r.IN_ICU_MORTALITY==1 and dh is None:
            audit['decomp_death_stay_without_trusted_time']+=1
        for t in np.arange(0,duration,sample_rate):
            if t<=4.0 or t<=first:
                continue
            t=round(float(t),4)
            # Reject the death instant itself, not just strictly later times.
            # Do this BEFORE writing LOS, so both hourly tasks share the same
            # set of clinically valid prediction timestamps.
            if dh is not None and t >= dh-clock_eps:
                audit['temporal_postdeath_points_excluded']+=1
                continue
            los.append({'STAY':r.STAY,'PERIOD_LENGTH_HOURS':t,
                        'Y_TRUE':round(duration-t,4)})
            shared._flush(sink_los,los)
            if dh is not None:
                delta=dh-t
                if clock_eps < delta <= 24.0+clock_eps:
                    y=1.0
                elif delta>24.0+clock_eps and t+24.0 <= duration+clock_eps:
                    y=0.0
                else:
                    audit['decomp_unknown_points']+=1
                    continue
            elif (pd.notna(r.IN_ICU_MORTALITY)
                  and r.IN_ICU_MORTALITY==0
                  and not bool(r.DEATH_STATUS_CONFLICT)
                  and t+24.0 <= duration+clock_eps):
                y=0.0
            else:
                # Explicit survival at discharge is NOT a guarantee of a
                # fully observed future 24h ICU prediction interval.
                audit['decomp_unknown_points']+=1
                continue
            decomp.append({'STAY':r.STAY,'PERIOD_LENGTH_HOURS':t,'Y_TRUE':y})
            if y==1.0:
                audit['decomp_positive_rows']+=1
            else:
                audit['decomp_negative_rows']+=1
            shared._flush(sink_decomp,decomp)
    sink_los.write(los);sink_decomp.write(decomp)
    pd.DataFrame(mort,columns=['STAY','PERIOD_LENGTH_HOURS','Y_TRUE']).to_csv(
        label_dir/'mortality_48h.csv',index=False)
    audit['mortality_48h_samples']=len(mort)
    audit['mortality_48h_labeled']=sum(pd.notna(x['Y_TRUE']) for x in mort)
    audit['mortality_48h_positive']=sum(x['Y_TRUE']==1 for x in mort)
    audit['mortality_48h_negative']=sum(x['Y_TRUE']==0 for x in mort)
    audit['mortality_48h_missing']=sum(pd.isna(x['Y_TRUE']) for x in mort)
    audit['los_temporal_rows']=sink_los.total
    audit['decomp_labeled_rows']=sink_decomp.total
    if audit['los_temporal_rows']-audit['decomp_labeled_rows']!=audit['decomp_unknown_points']:
        raise RuntimeError('SICdb LOS/decomp missingness accounting mismatch')


def validate(raw_dir:Path,mapping_dir:Path):
    for name in ('cases','d_references','laboratory','data_float_h','medication'):
        getfile(raw_dir,name)
    for name in ('Mapping_observation.csv','Mapping_medication.csv',
                 'Mapping_medication_label.csv','Mapping_procedure.csv',
                 'unified_feature_config.py','unified_medication_config.py',
                 'procedure_config.py','core_disease_config_icd10.yaml'):
        shared.required_file(mapping_dir,name)


def run(*, raw_dir:Path, mapping_dir:Path, output_dir:Path, seed:int=42,
        train_ratio:float=.8,split_unit:str='stay',chunk_size:int=300_000,
        sample_rate:float=1.0,force:bool=False,progress:bool=True)->None:
    raw_dir,mapping_dir,output_dir=map(Path,(raw_dir,mapping_dir,output_dir))
    validate(raw_dir,mapping_dir)
    observation_config=shared.load_module(mapping_dir/'unified_feature_config.py','harmoicu_sicdb_observation')
    med_config=shared.load_module(mapping_dir/'unified_medication_config.py','harmoicu_sicdb_medication')
    procedure_config=shared.load_module(mapping_dir/'procedure_config.py','harmoicu_sicdb_procedures')
    recipes=getattr(observation_config,'FEATURE_RECIPES',None)
    if not isinstance(recipes,dict):raise ValueError('unified_feature_config.py must export FEATURE_RECIPES')
    ref_by_id,ref_by_value=load_refs(getfile(raw_dir,'d_references'))
    obs_map,obs_problems=obsmap(mapping_dir/'Mapping_observation.csv',ref_by_value,recipes)
    med_map=medmap(mapping_dir/'Mapping_medication.csv')
    # Verify the exact supplied mapping against the administration runtime config.
    for drugid,name in med_map.items():
        config_name=med_config.SOURCE_MAPPING.get(('SICDB','MEDICATION','DRUGID',drugid))
        if config_name!=name:
            raise ValueError(f'Mapping_medication and unified_medication_config disagree for SICdb DrugID={drugid}: {name!r} vs {config_name!r}')
    configured={sid:name for (db,tab,typ,sid),name in med_config.SOURCE_MAPPING.items()
                if (db,tab,typ)==('SICDB','MEDICATION','DRUGID')}
    if configured!=med_map:
        raise ValueError('SICdb medication config contains mapped DrugIDs not present in Mapping_medication.csv')
    proc_map=procedure_config.load_mapping(mapping_dir/'Mapping_procedure.csv')
    if any(db=='SICDB' for db,_ in proc_map):
        raise ValueError('Unexpected SICdb procedure mapping: review strict source before enabling')
    if output_dir.exists() and not force:
        raise RuntimeError(f'Output already exists: {output_dir}; use --force to replace')
    tmp=output_dir.with_name(output_dir.name+'__INCOMPLETE')
    if tmp.exists():
        if not force:raise RuntimeError(f'Incomplete output: {tmp}; use --force to restart')
        shutil.rmtree(tmp)
    for folder in ('Input','Label','Split','Audit'):(tmp/folder).mkdir(parents=True,exist_ok=True)
    inp,lab,spl,aud=(tmp/x for x in ('Input','Label','Split','Audit'))
    sinks={
        'observation':shared.ParquetSink(inp/'observations.parquet',shared.INPUT_OBS_SCHEMA),
        'medication':shared.ParquetSink(inp/'medications.parquet',shared.INPUT_MED_SCHEMA),
        'procedure_event':shared.ParquetSink(inp/'procedure_events.parquet',shared.INPUT_PROC_SCHEMA),
        'procedure_continuous':shared.ParquetSink(inp/'procedure_continuous.parquet',shared.INPUT_PROC_SCHEMA),
        'prescription_source':shared.ParquetSink(lab/'prescription_events.parquet',shared.RX_SCHEMA),
        'los':shared.ParquetSink(lab/'los_hourly.parquet',shared.TEMPORAL_LABEL_SCHEMA),
        'decomp':shared.ParquetSink(lab/'decompensation_hourly.parquet',shared.TEMPORAL_LABEL_SCHEMA),
    }
    audit=Counter()
    try:
        print('\n[Stage 1/8] SICdb case cohort, ICUOffset, six static fields',flush=True)
        c,all_icu=cohort(raw_dir,ref_by_id,audit,progress)
        if c.empty:raise RuntimeError('No eligible SICdb cases with age and valid ICUOffset')
        split=shared.make_split(c,seed=seed,ratio=train_ratio,unit=split_unit)
        split.to_csv(spl/'train_test.csv',index=False)
        for name in ('train','test'):
            split.loc[split.PARTITION.eq(name)].to_csv(spl/f'{name}_stays.csv',index=False)
        audit['train_stays']=int(split.PARTITION.eq('train').sum())
        audit['test_stays']=int(split.PARTITION.eq('test').sum())
        save_sicdb_static(c,inp,aud)
        c.groupby(['HOSPITALDISCHARGETYPE','DISCHARGESTATE',
                   'IN_HOSPITAL_MORTALITY','IN_ICU_MORTALITY'],
                  dropna=False).size().rename('N').reset_index().to_csv(
            aud/'death_evidence_summary.csv',index=False)
        pd.DataFrame([
            {'FIELD':'HospitalDischargeType','CODE':code,'DECODED':desc,'OUTCOME':out}
            for code,(desc,out) in HOSPITAL_OUTCOMES.items()
        ] + [
            {'FIELD':'DischargeState','CODE':code,'DECODED':desc,'OUTCOME':out}
            for code,(desc,out) in ICU_OUTCOMES.items()
        ]).to_csv(aud/'death_codebook_used.csv',index=False)
        # Unknown HospitalDischargeType codes are reported for site-specific review,
        # rather than mapping them arbitrarily to alive (0).
        unknown_outcome = c.loc[c.IN_HOSPITAL_MORTALITY.isna(), ['HOSPITALDISCHARGETYPE']].copy()
        unknown_outcome['DECODED_VALUE'] = unknown_outcome.HOSPITALDISCHARGETYPE.map(
            lambda x: decode(x, ref_by_id))
        if not unknown_outcome.empty:
            (unknown_outcome.value_counts(dropna=False).rename('N').reset_index()
                .to_csv(aud/'unresolved_hospital_discharge_types.csv', index=False))
        else:
            pd.DataFrame(columns=['HOSPITALDISCHARGETYPE','DECODED_VALUE','N']).to_csv(
                aud/'unresolved_hospital_discharge_types.csv', index=False)
        print('\n[Stage 2/8] ICD-10 primary-diagnosis phenotyping',flush=True)
        diseases=phenotypes(c,mapping_dir,lab,audit,progress)
        print('\n[Stage 3/8] Observed SICdb ICU readmission (positive-only; others missing)',flush=True)
        readmission(c,all_icu,lab,audit,progress)
        first_hour={}
        print('\n[Stage 4/8] Laboratory + data_float_h observations',flush=True)
        extract_observations(raw_dir,c,obs_map,recipes,ref_by_id,sinks['observation'],
                             chunk_size,audit,first_hour,progress)
        print('\n[Stage 5/8] SICdb MEDICATION mapped source records (NAME_ONLY; delivery uncertain)',flush=True)
        extract_medications(raw_dir,c,med_map,med_config,ref_by_id,sinks['medication'],
                            chunk_size,audit,first_hour,progress)
        print('\n[Stage 6/8] No approved SICdb procedure sources: empty output',flush=True)
        print('\n[Stage 7/8] No approved SICdb prescription mapping: labels missing',flush=True)
        rx_classes=unavailable_prescription_labels(c,mapping_dir,lab,audit)
        print('\n[Stage 8/8] 48h mortality, case-end LOS, corroborated-time decomp',flush=True)
        temporal(c,first_hour,lab,sample_rate,sinks['los'],sinks['decomp'],audit,progress)
        if audit['mortality_48h_samples'] and audit['mortality_48h_labeled']==0:
            raise RuntimeError('SICdb 48h mortality still entirely NULL; check German discharge codebook and eligibility')
        for s in sinks.values():s.close()
        shared.write_procedure_duration_summary(inp/'procedure_continuous.parquet',
                                                inp/'procedure_continuous_duration_by_stay.csv')
        pd.DataFrame(obs_problems,columns=['NAME','SOURCE','REASON']).to_csv(
            aud/'unresolved_observation_mapping.csv',index=False)
        # Source clock is deliberately NOT an absolute calendar timestamp.
        metadata={'database':'SICdb','source_dir':str(raw_dir),'mapping_dir':str(mapping_dir),
            'sample_definition':'one SICdb CaseID per ICU case; duplicate ICU stays not dropped',
            'age_policy':'use anonymized AgeOnAdmission directly, 18<=AGE<150',
            'static_features':['AGE','GENDER','RACE_ETHNICITY','ADMISSION_TYPE','ICU_TYPE','PRIOR_ICU_STAYS'],
            'static_notes':'HospitalUnit is last unit used, not necessarily original ICU. Race unavailable. Prior stays only where relative start offsets permit ranking.',
            'icu_window':'ICUOffset to TimeOfStay, both sec from original MetaVision case admission',
            'los_definition':'(TimeOfStay-ICUOffset)/3600; case-end proxy may include ward periods/preceding surgery corrected at ICU start; prediction timestamps at/after corroborated death removed',
            'mortality_definition':'Explicit SICdb German discharge codebook cross-validated against d_references; 3130 Sterbefall is death; 3129/3131/3132 are survived departure; unknown/conflicts -> NULL. One-year OffsetOfDeath is not itself mortality evidence.',
            'decomp_definition':'24h ICU death after prediction time: positive only if corroborated precise ICU death occurs in (t,t+24h]; negative only with a full subsequent 24h ICU-case observation window and no known ICU death; otherwise sample not emitted. Predictive timestamps at/after corroborated death are excluded. ICU case-end remains a proxy.',
            'phenotype_definition':'43 ICD10Main primary diagnosis only; absent primary code != proven clinical absence of each disease; missing primary code -> NULL',
            'readmission_definition':'OffsetAfterFirstAdmission relative admission offset; 1 if next observed SICdb ICU case is within window, 0 only when a next SICdb ICU case is observed later than the window, missing if no next case; intra-SICdb observation only, other hospitals not captured',
            'medication_definition':'MEDICATION mapped DrugID + ICU time + verified State_0..State_3 source code, positive documented amount/rate; retain NAME-ONLY (unknown delivery state; no asserted administered dose); shared name Mapping/Config verified',
            'procedure_definition':'No SICdb approved sources in Mapping_procedure.csv; outputs empty',
            'prescription_definition':'No SICdb mapping in Mapping_medication_label.csv; labels unavailable (NULL), not all negative',
            'split_policy':f'random {split_unit}, {train_ratio:.0%}/{1-train_ratio:.0%}, seed={seed}; no label stratification',
            'phenotype_classes':len(diseases),'prescription_label_classes_unavailable':rx_classes,'observation_concepts_mapped':len({v['name'] for tab in ('LABORATORY','DATA_FLOAT_H') for v in obs_map[tab].values()}),
            'medication_concepts_mapped':len(set(med_map.values())),
            'sicdb_givenstate_semantics_verified':False,
            'sicdb_medication_dose_claim':'none; NAME_ONLY',
            'parquet_counts':{k:s.total for k,s in sinks.items()},'counts':dict(sorted(audit.items()))}
        (aud/'summary.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        with (aud/'counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
            wr=csv.writer(f);wr.writerow(['METRIC','COUNT']);wr.writerows(sorted(audit.items()))
        (aud/'README.txt').write_text('SICdb repaired Stage1. Hospital mortality uses explicit German departure codebook, '
            'ICU mortality uses explicit ICU discharge codes, and impossible combinations are NULL. '
            'One-year OffsetOfDeath alone never proves current death. Hourly death uses BOTH death statuses '
            'plus offset inside current case. No prediction at/after corroborated death; 24h negatives require the full 24h case window. TimeOfStay may not equal real ICU discharge. '
            'MEDICATION events are NAME-ONLY source records: State_0..3 execution semantics UNKNOWN; '
            'not confirmed administrations or doses. ICD10Main is primary only. '
            'No prescription or procedure mapping is available. Input and Label separate.\n',encoding='utf-8')
        if output_dir.exists():shutil.rmtree(output_dir)
        tmp.rename(output_dir)
        print(f'\n[SICdb DONE] {len(c):,} ICU cases -> {output_dir}',flush=True)
    except BaseException:
        for s in sinks.values():
            try:s.close()
            except Exception:pass
        print(f'\n[FAILED] Partial SICdb files remain at {tmp}',flush=True)
        raise
