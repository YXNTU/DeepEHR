#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage 1 | Northwestern ICU (NWICU) database, official v0.1.0 layout.

One distinct nw_icu/icustays.stay_id = one independent ICU sample. Do not
collapse repeat ICU stays or remove care-unit transfers. Follow the SAME
schemas, six static inputs, label names, random split and CLI as MIMIC-III/IV.

Uses the FINAL eight-database Mapping/Config files in ../mapping, not historical
Mapping_Table_NWICU.csv or nwicu_feature_config.py.

NWICU differences:
 * Observation mapping is SOURCE_TABLE:LABEL, resolved through d_items/d_labitems.
 * NWICU EMAR records have Applied/Confirmed/Not Given statuses, not
   Administered. Applied/Confirmed are retained as qualified NAME-ONLY
   recorded medication events; administration is NOT independently verified.
   Not Given is always excluded; no prescription dose is inferred.
 * PRESCRIPTIONS is label-only, matched by NDC or ORIGINAL_NAME.
 * Procedure mapping approves 8 NWICU discrete EVENT items, no CONTINUOUS.
 * Hospital mortality uses explicit discharge evidence with conservative
   exclusion of contradictory/hospice records (NOT hospital_expire_flag alone).
 * Decompensation is ICU death in next 24h, with trustworthy full timestamp
   and complete ICU observation horizon; unresolved labels remain NaN.
 * An observed next stay is a known ICU readmission; missing external hospital
   follow-up is NOT proven. Keep same MIMIC-style 48h/7d/14d/30d file schema.

Run: python run_stage1.py --db NWICU [--force]
Raw files are read-only. Output: Stage1data/NWICU/{Input,Label,Split,Audit}.
"""
from __future__ import annotations

import bisect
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

STR, F64 = shared.STR, shared.F64
STAY_PREFIX = 'NWICU_'
WINDOWS = ((48, '48h'), (168, '7d'), (336, '14d'), (720, '30d'))
RX_SCHEMA = {
    'STAY': STR, 'NAME': STR, 'SOURCE_TABLE': STR, 'NDC': STR,
    'DRUG_NAME': STR, 'PRESCRIPTION_STARTTIME': STR, 'TIME_PRECISION': STR,
}


def _find(raw_dir: Path, domain: str, name: str, required: bool = True) -> Path | None:
    """Prefer local nw_hosp/nw_icu; also accept official hosp/icu and .csv.gz."""
    dirs = [raw_dir / ('nw_' + domain), raw_dir / domain, raw_dir]
    if raw_dir.is_dir():
        dirs += [p / ('nw_' + domain) for p in raw_dir.iterdir() if p.is_dir()]
        dirs += [p / domain for p in raw_dir.iterdir() if p.is_dir()]
    for folder in dirs:
        if not folder.is_dir():
            continue
        files = {p.name.casefold(): p for p in folder.iterdir() if p.is_file()}
        for ext in ('.csv', '.csv.gz'):
            if (name + ext).casefold() in files:
                return files[(name + ext).casefold()]
    if required:
        raise FileNotFoundError(f'NWICU source missing: {domain}/{name}.csv[.gz] under {raw_dir}')
    return None


def _small(path: Path, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> pd.DataFrame:
    names = {str(c).strip().upper(): c for c in pd.read_csv(path, nrows=0).columns}
    missing = set(required) - set(names)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    chosen = {names[n] for n in required + tuple(c for c in optional if c in names)}
    frame = pd.read_csv(path, usecols=lambda c: c in chosen, low_memory=False)
    frame.columns = frame.columns.str.strip().str.upper()
    for k in optional:
        if k not in frame:
            frame[k] = np.nan
    return frame


def _scan(path: Path, required: tuple[str, ...], optional: tuple[str, ...] = (),
          *, size: int, progress: bool, metrics: dict | None = None):
    names = {str(c).strip().upper(): str(c) for c in pd.read_csv(path, nrows=0).columns}
    missing = set(required) - set(names)
    if missing:
        raise ValueError(f'{path}: missing required columns {sorted(missing)}')
    usecols = [names[c] for c in (*required, *optional) if c in names]
    for frame in shared._chunk_read(path, size=size, usecols=usecols, dtype=str,
                                   progress_label=path.name, progress=progress,
                                   sample_metrics=metrics):
        frame.columns = frame.columns.str.strip().str.upper()
        yield frame


def _token(v: Any) -> str:
    return '' if pd.isna(v) else str(v).strip()


def _norm(v: Any) -> str:
    return ' '.join(_token(v).casefold().split())


def _norm_code(v: Any) -> str:
    return re.sub(r'[.\s]', '', _token(v).upper())


def _id(v: Any) -> str:
    return shared.norm_id(v)


def _num(v: Any) -> float | None:
    return shared.n_value(v)


def _metrics(n: int) -> dict[str, int]:
    return {'total_samples': n, 'linked_samples': 0, 'clean_samples': 0}


def _sex(v: Any) -> str:
    x = _norm(v)
    if x in ('m', 'male'):
        return 'MALE'
    if x in ('f', 'female'):
        return 'FEMALE'
    return 'UNKNOWN'


def _race(v: Any) -> str:
    text = _norm(v)
    if not text or text in {'unknown', 'other/unknown', 'not specified', 'declined', 'nan'}:
        return 'UNKNOWN'
    if text.startswith(('non-hispanic', 'non hispanic', 'not hispanic')):
        text = re.sub(r'^(non[- ]hispanic|not hispanic)\b', '', text).strip(' /-')
    elif 'hispanic' in text or 'latino' in text:
        return 'HISPANIC_LATINO'
    if 'white' in text or 'caucasian' in text:
        return 'WHITE'
    if 'black' in text or 'african' in text:
        return 'BLACK'
    if 'asian' in text:
        return 'ASIAN'
    return 'OTHER'


def _parsed_datetime(series: pd.Series) -> pd.Series:
    """Parse mixed full timestamps and dates on pandas 1.x / 2.x, without guessing.

    Raise if an originally nonempty value cannot be parsed. A malformed source
    death timestamp must not silently become an apparently absent death.
    """
    original = series.astype('string').str.strip()
    values = original.mask(original.eq('') | original.str.lower().isin(['nan','none','null']))
    try:
        parsed = pd.to_datetime(values, format='mixed', errors='coerce')
    except (ValueError, TypeError):
        parsed = pd.to_datetime(values, errors='coerce')
    missing = values.notna() & parsed.isna()
    if missing.any():
        cache = {str(x): pd.to_datetime(str(x), errors='coerce') for x in values[missing].unique()}
        fixed = pd.to_datetime(values[missing].map(cache), errors='coerce')
        parsed.loc[missing] = fixed
    if (values.notna() & parsed.isna()).any():
        examples = values.loc[values.notna() & parsed.isna()].head(4).tolist()
        raise ValueError(f'Unparseable NWICU clinical timestamp(s): {examples}')
    return parsed


def _bool(x: pd.Series) -> pd.Series:
    """Safe, two-valued boolean predicate for nullable pandas data."""
    return x.fillna(False).astype(bool)


def _discharge_class(value: Any) -> str:
    v = ' '.join(_token(value).upper().split())
    if v == 'EXPIRED':
        return 'EXPIRED'
    if v == 'EXPIRED - HOSPICE':
        return 'EXPIRED_HOSPICE_UNRESOLVED'
    if v in ('', 'UNKNOWN', 'UNABLE TO DETERMINE', 'OTHER', 'NULL', 'NAN'):
        return 'UNKNOWN'
    return 'SURVIVAL_DISCHARGE'


def _death_time_multi_admission_ambiguous(admissions: pd.DataFrame) -> set:
    """Find death timestamps that fall in >1 hospital interval for a patient.

    A patient-wide DEATHTIME may be copied into several rows. That alone is NOT
    evidence the time is wrong: if exactly one admission contains it, assigning
    it to that admission is temporally unambiguous.
    """
    ambiguous = set()
    for sid, group in admissions.groupby('SUBJECT_ID', sort=False):
        times = group.DEATHTIME.dropna().unique()
        if not len(times):
            continue
        for t in times:
            in_window = (group.ADMITTIME.le(t) & group.DISCHTIME.ge(t)).fillna(False)
            if int(in_window.sum()) > 1:
                ambiguous.add((int(sid), pd.Timestamp(t)))
    return ambiguous


def classify_death_evidence(frame: pd.DataFrame, admissions: pd.DataFrame,
                            audit: Counter) -> None:
    """Conservative stay-level outcomes from source discharge + death timing.

    Hospital death: explicit EXPIRED if not contradicted by death date/time.
    Hosp-survival: explicit non-death discharge, flag=0, no interval conflicts.
    Anything else: NaN. Neither HOSPITAL_EXPIRE_FLAG=0 nor a repeated patient
    DEATHTIME is independently treated as survival/death evidence.

    An exact timestamp for 24h deterioration must additionally be within the
    specific admission, have time-of-day information, not equal 00:00:00 (a
    common possible date imputation), and be uniquely attributable to ONE
    hospital admission. This intentionally sacrifices some label coverage.
    """
    cl = frame.DISCHARGE_LOCATION.map(_discharge_class)
    flag = pd.to_numeric(frame.HOSPITAL_EXPIRE_FLAG, errors='coerce')
    hospital_ok = _bool(frame.ADMITTIME.notna() & frame.DISCHTIME.notna()
                        & frame.DISCHTIME.ge(frame.ADMITTIME))
    timed = _bool(frame.DEATHTIME.notna())
    time_in = _bool(hospital_ok & timed & frame.DEATHTIME.ge(frame.ADMITTIME)
                    & frame.DEATHTIME.le(frame.DISCHTIME))
    time_before = _bool(timed & frame.DEATHTIME.lt(frame.ADMITTIME))
    time_after = _bool(timed & frame.DEATHTIME.gt(frame.DISCHTIME))
    dod = frame.DOD
    dod_before = _bool(dod.notna() & frame.ADMITTIME.notna() &
                       dod.dt.normalize().lt(frame.ADMITTIME.dt.normalize()))
    dod_after = _bool(dod.notna() & frame.DISCHTIME.notna() &
                      dod.dt.normalize().gt(frame.DISCHTIME.dt.normalize()))
    dod_overlap = _bool(dod.notna() & hospital_ok &
                        dod.dt.normalize().ge(frame.ADMITTIME.dt.normalize()) &
                        dod.dt.normalize().le(frame.DISCHTIME.dt.normalize()))

    ambiguous_keys = _death_time_multi_admission_ambiguous(admissions)
    ambiguous_time = pd.Series([pd.notna(d) and (int(s), pd.Timestamp(d)) in ambiguous_keys
                                for s, d in zip(frame.SUBJECT_ID, frame.DEATHTIME)], index=frame.index)
    is_dead = cl.eq('EXPIRED')
    is_survival = cl.eq('SURVIVAL_DISCHARGE')
    # Do not turn a death-record disagreement into a clinical label.
    died = _bool(is_dead & hospital_ok & ~(time_before | time_after)
                 & ~dod_before & ~dod_after & ~ambiguous_time & flag.isin((0, 1)))
    survived = _bool(is_survival & hospital_ok & flag.eq(0) & ~time_in &
                     ~time_before & ~dod_before & ~dod_overlap)
    frame['IN_HOSPITAL_MORTALITY'] = np.nan
    frame.loc[died, 'IN_HOSPITAL_MORTALITY'] = 1.0
    frame.loc[survived, 'IN_HOSPITAL_MORTALITY'] = 0.0
    frame['DEATH_EVIDENCE'] = 'UNRESOLVED'
    frame.loc[survived, 'DEATH_EVIDENCE'] = 'SURVIVED_DISCHARGE'
    frame.loc[died, 'DEATH_EVIDENCE'] = 'EXPIRED_DISCHARGE'

    # Preserve the reason for every unresolved group (in Audit only).
    reason = pd.Series('OTHER_CONFLICT', index=frame.index, dtype='object')
    reason.loc[cl.eq('UNKNOWN')] = 'UNKNOWN_DISCHARGE'
    reason.loc[cl.eq('EXPIRED_HOSPICE_UNRESOLVED')] = 'EXPIRED_HOSPICE_UNVERIFIED'
    reason.loc[time_in & is_survival] = 'DEATH_TIME_IN_SURVIVAL_DISCHARGE'
    reason.loc[dod_overlap & is_survival & ~time_in] = 'DOD_DAY_OVERLAPS_SURVIVAL_DISCHARGE'
    reason.loc[(time_before | time_after) & is_dead] = 'EXPIRED_WITH_CONFLICTING_DEATH_TIME'
    reason.loc[ambiguous_time] = 'TIMESTAMP_IN_MULTIPLE_ADMISSIONS'
    reason.loc[is_survival & flag.eq(1)] = 'FLAG1_WITH_SURVIVAL_DISCHARGE'
    reason.loc[~hospital_ok] = 'INVALID_HOSPITAL_INTERVAL'
    reason.loc[died] = 'EXPIRED_DISCHARGE'
    reason.loc[survived] = 'SURVIVED_DISCHARGE'
    frame['DEATH_EVIDENCE_REASON'] = reason

    # NWICU death times may be patient-wide, date-only, or padded to midnight.
    # Treat those as non-exact even when the date is a genuine death date.
    raw = frame['DEATHTIME_RAW'].astype('string').fillna('').str.strip()
    date_only = raw.str.fullmatch(r'\d{4}-\d{2}-\d{2}').fillna(False)
    at_midnight = _bool(timed & frame.DEATHTIME.dt.hour.eq(0) &
                        frame.DEATHTIME.dt.minute.eq(0) &
                        frame.DEATHTIME.dt.second.eq(0))
    trusted = _bool(died & time_in & ~date_only & ~at_midnight & ~ambiguous_time)
    frame['DEATH_TIME_TRUSTED'] = trusted
    # ICU and hospital clocks can disagree (e.g. ICU registration before the
    # formal hospital admission). Do NOT discard every early-start ICU stay:
    # use only their overlapping, observable in-hospital time for prediction.
    # A recorded ICU OUTTIME after hospital DISCHTIME, however, makes ICU exit
    # and ICU-death attribution unverifiable. Fail closed for that entire stay.
    icu_ok = _bool(frame.INTIME.notna() & frame.OUTTIME.notna()
                   & frame.OUTTIME.gt(frame.INTIME))
    early_start = _bool(hospital_ok & frame.INTIME.lt(frame.ADMITTIME))
    late_end = _bool(hospital_ok & frame.OUTTIME.gt(frame.DISCHTIME))
    valid_icu_window = _bool(hospital_ok & icu_ok
                             & frame.OUTTIME.le(frame.DISCHTIME)
                             & frame.OUTTIME.gt(frame.ADMITTIME)
                             & frame.INTIME.lt(frame.DISCHTIME))
    frame['ICU_START_BEFORE_HOSPITAL'] = early_start
    frame['ICU_END_AFTER_HOSPITAL'] = late_end
    frame['ICU_HOSPITAL_INTERVAL_OK'] = valid_icu_window

    # Trusted deaths are already known to lie inside the hospital interval.
    # ICU positives and negatives both require a credible ICU exit boundary.
    # The effective beginning is max(INTIME, ADMITTIME), NOT an arbitrary
    # time tolerance; no pre-hospital prediction landmark is considered valid.
    effective_start = frame.INTIME.where(frame.INTIME.ge(frame.ADMITTIME),frame.ADMITTIME)
    within_icu_raw = _bool(trusted & frame.DEATHTIME.ge(frame.INTIME)
                           & frame.DEATHTIME.le(frame.OUTTIME))
    within_icu = _bool(valid_icu_window & trusted
                       & frame.DEATHTIME.ge(effective_start)
                       & frame.DEATHTIME.le(frame.OUTTIME))
    after_icu = _bool(valid_icu_window & trusted & frame.DEATHTIME.gt(frame.OUTTIME))
    frame['IN_ICU_MORTALITY'] = np.nan
    frame.loc[survived & valid_icu_window, 'IN_ICU_MORTALITY'] = 0.0
    frame.loc[within_icu, 'IN_ICU_MORTALITY'] = 1.0
    frame.loc[after_icu, 'IN_ICU_MORTALITY'] = 0.0

    audit['icu_start_before_hospital_admit'] = int(early_start.sum())
    audit['icu_end_after_hospital_discharge'] = int(late_end.sum())
    audit['icu_hospital_interval_invalid_stays'] = int((~valid_icu_window).sum())
    audit['icu_death_raw_positive_suppressed_by_interval'] = int((within_icu_raw & ~valid_icu_window).sum())
    audit['death_evidence_hospital_positive'] = int(died.sum())
    audit['death_evidence_hospital_negative'] = int(survived.sum())
    audit['death_evidence_hospital_unresolved'] = int(frame.IN_HOSPITAL_MORTALITY.isna().sum())
    audit['death_evidence_icu_positive_precise'] = int(within_icu.sum())
    audit['death_evidence_icu_unresolved'] = int(frame.IN_ICU_MORTALITY.isna().sum())
    audit['death_time_date_only'] = int(date_only.sum())
    audit['death_time_midnight_untrusted'] = int(at_midnight.sum())
    audit['death_time_multi_admission_ambiguous'] = int(ambiguous_time.sum())
    audit['death_flag_zero_but_expired'] = int((flag.eq(0) & is_dead).sum())
    audit['expired_hospice_unresolved'] = int(cl.eq('EXPIRED_HOSPICE_UNRESOLVED').sum())


def cohort(raw_dir: Path, audit: Counter, progress: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    patients = _small(_find(raw_dir, 'hosp', 'patients'),
                      ('SUBJECT_ID', 'GENDER', 'ANCHOR_AGE', 'ANCHOR_YEAR'), ('DOD',))
    admissions = _small(_find(raw_dir, 'hosp', 'admissions'),
                        ('SUBJECT_ID', 'HADM_ID', 'ADMITTIME', 'DISCHTIME', 'DISCHARGE_LOCATION'),
                        ('DEATHTIME', 'HOSPITAL_EXPIRE_FLAG', 'ADMISSION_TYPE', 'RACE', 'ETHNICITY'))
    icu = _small(_find(raw_dir, 'icu', 'icustays'),
                 ('SUBJECT_ID', 'HADM_ID', 'STAY_ID', 'INTIME', 'OUTTIME'),
                 ('FIRST_CAREUNIT', 'LAST_CAREUNIT'))
    for frame, cols in ((patients, ('SUBJECT_ID',)),
                        (admissions, ('SUBJECT_ID', 'HADM_ID')),
                        (icu, ('SUBJECT_ID', 'HADM_ID', 'STAY_ID'))):
        for c in cols:
            frame[c] = pd.to_numeric(frame[c], errors='coerce')
    for c in ('INTIME', 'OUTTIME'):
        icu[c] = shared.dt(icu[c])
    admissions['DEATHTIME_RAW'] = admissions.DEATHTIME.copy()
    for c in ('ADMITTIME', 'DISCHTIME', 'DEATHTIME'):
        admissions[c] = _parsed_datetime(admissions[c])
    patients['DOD'] = _parsed_datetime(patients['DOD'])
    # Fail on duplicate source identity instead of silently keeping an arbitrary
    # row, especially when the duplicated row may carry a different outcome.
    for source, frame, key in (
        ('patients', patients, 'SUBJECT_ID'),
        ('admissions', admissions, 'HADM_ID'),
        ('icustays', icu, 'STAY_ID')):
        valid_key=frame[key].notna()
        if frame.loc[valid_key,key].duplicated().any():
            raise ValueError(f'NWICU {source}: duplicate {key}, refusing mortality labeling')
    icu = icu.dropna(subset=['SUBJECT_ID', 'HADM_ID', 'STAY_ID', 'INTIME', 'OUTTIME'])
    icu = icu[icu.OUTTIME > icu.INTIME].copy()
    icu = icu.drop_duplicates(subset=['STAY_ID']).rename(columns={'STAY_ID': 'ICUSTAY_ID'})
    for c in ('SUBJECT_ID', 'HADM_ID', 'ICUSTAY_ID'):
        icu[c] = icu[c].astype('int64')
    icu = icu.sort_values(['SUBJECT_ID', 'INTIME', 'ICUSTAY_ID']).reset_index(drop=True)
    # Strictly earlier admission times, never count simultaneous ICU starts.
    icu['PRIOR_ICU_STAYS'] = icu.groupby('SUBJECT_ID')['INTIME'].rank(method='min').astype(int) - 1
    all_icu = icu.copy()
    patients = patients.dropna(subset=['SUBJECT_ID']).drop_duplicates(subset=['SUBJECT_ID'])
    admissions = admissions.dropna(subset=['SUBJECT_ID', 'HADM_ID']).drop_duplicates(subset=['HADM_ID'])
    c = icu.merge(admissions, on=['SUBJECT_ID', 'HADM_ID'], how='inner', validate='many_to_one')
    c = c.merge(patients, on='SUBJECT_ID', how='inner', validate='many_to_one')
    a = pd.to_numeric(c['ANCHOR_AGE'], errors='coerce')
    y = pd.to_numeric(c['ANCHOR_YEAR'], errors='coerce')
    age = np.empty(len(c), dtype=float)
    with tqdm(total=len(c), desc='Cohort AGE screening', unit='stays',
              disable=not progress, dynamic_ncols=True) as bar:
        for i in range(0, len(c), 10_000):
            j = min(i + 10_000, len(c))
            age[i:j] = a.iloc[i:j].to_numpy() + c.INTIME.dt.year.iloc[i:j].to_numpy() - y.iloc[i:j].to_numpy()
            bar.update(j-i)
    c['AGE'] = age
    audit['excluded_age_or_missing_anchor'] = int((~c.AGE.ge(18) | ~c.AGE.lt(150)).sum())
    c = c[c.AGE.ge(18) & c.AGE.lt(150)].copy()
    c['STAY'] = STAY_PREFIX + c.ICUSTAY_ID.astype(str)
    c['GENDER'] = c.GENDER.map(_sex)
    race = c['RACE'].where(c['RACE'].notna() & c['RACE'].astype(str).str.strip().ne(''), c['ETHNICITY'])
    c['RACE_ETHNICITY'] = race.map(_race)
    for fld in ('ADMISSION_TYPE', 'FIRST_CAREUNIT', 'LAST_CAREUNIT'):
        c[fld] = c[fld].fillna('UNKNOWN').astype(str).str.strip().str.upper()
        c.loc[c[fld].isin(('NAN', '', 'NONE')), fld] = 'UNKNOWN'
    c['ICU_TYPE'] = c.FIRST_CAREUNIT
    c['LOS_HOURS'] = (c.OUTTIME - c.INTIME).dt.total_seconds() / 3600
    # Validate all source mortality signals before producing any labels.
    # HOSPITAL_EXPIRE_FLAG is unreliable in NWICU (many EXPIRED have flag=0).
    classify_death_evidence(c, admissions, audit)
    audit['cohort_stays'] = len(c)
    audit['cohort_patients'] = c.SUBJECT_ID.nunique()
    audit['static_race_unknown'] = int(c.RACE_ETHNICITY.eq('UNKNOWN').sum())
    audit['static_icu_type_unknown'] = int(c.ICU_TYPE.eq('UNKNOWN').sum())
    audit['static_admission_type_unknown'] = int(c.ADMISSION_TYPE.eq('UNKNOWN').sum())
    c = c.sort_values(['SUBJECT_ID','INTIME','ICUSTAY_ID']).reset_index(drop=True)
    return c, all_icu


def load_observation_map(path: Path, labdict: Path, chartdict: Path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or not {'UMLS_Name', 'NWICU_IDs'}.issubset(rows[0]):
        raise ValueError('Mapping_observation.csv needs UMLS_Name and NWICU_IDs')
    by_table = {'LABEVENTS': {}, 'CHARTEVENTS': {}}
    issues = []
    dictionaries = {}
    for name, file in [('LABEVENTS', labdict), ('CHARTEVENTS', chartdict)]:
        df = _small(file, ('ITEMID', 'LABEL'), ('UNITNAME',))
        d = defaultdict(list)
        units = {}
        for r in df.itertuples(index=False):
            sid = _id(r.ITEMID)
            key = _norm(r.LABEL)
            if sid and key:
                d[key].append(sid)
                units[sid] = _token(r.UNITNAME)
        dictionaries[name] = (d, units)
    for row in rows:
        concept = _token(row['UMLS_Name'])
        for cell in row['NWICU_IDs'].split('|'):
            cell = cell.strip()
            if not cell: continue
            if ':' not in cell:
                issues.append({'NAME':concept,'SOURCE':cell,'REASON':'invalid_table_label_format'});continue
            table, label = cell.split(':', 1)
            table = table.strip().upper()
            if table not in dictionaries:
                issues.append({'NAME':concept,'SOURCE':cell,'REASON':'unapproved_table'});continue
            found = dictionaries[table][0].get(_norm(label), [])
            if not found:
                issues.append({'NAME':concept,'SOURCE':cell,'REASON':'no_d_dictionary_label_match'});continue
            for sid in found:
                old = by_table[table].get(sid)
                if old and old != concept:
                    issues.append({'NAME':concept,'SOURCE':cell,'REASON':'ambiguous_itemid'});continue
                by_table[table][sid] = concept
    units = {t: dictionaries[t][1] for t in dictionaries}
    return by_table, units, issues


def load_medmap(path: Path, column: str, allowed_tables: set[str]):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'STANDARD_NAME', column}.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: required fields STANDARD_NAME, {column}')
        for row in reader:
            name = row['STANDARD_NAME'].strip()
            for item in json.loads(row.get(column) or '[]'):
                table = str(item.get('source_table','')).upper().strip()
                kind = str(item.get('id_type','')).upper().strip()
                sid = str(item.get('source_id','')).strip()
                if table not in allowed_tables or not name or not kind or not sid:
                    raise ValueError(f'Bad mapping entry in {path}: {item}')
                # Identifiers such as NDC retain leading zeros and separators.
                key = (table,kind,_norm(sid) if kind=='ORIGINAL_NAME' else sid)
                if key in result and result[key]!=name:
                    raise ValueError(f'Ambiguous {key}: {result[key]} or {name}')
                result[key]=name
    return result


def _verify_config(med_map: dict, medcfg):
    for (table,kind,sid),name in med_map.items():
        key=('NWICU',table,kind,_norm(sid))
        if medcfg.SOURCE_MAPPING.get(key)!=name:
            raise ValueError(f'unified_medication_config.py differs from Mapping_medication.csv: {key} {name}')


def observations(raw_dir:Path, cohort:pd.DataFrame, obsmap:dict, item_units:dict, recipes:dict,
                 sink:shared.ParquetSink, size:int, audit:Counter, first_hour:dict, progress:bool):
    for domain,table in (('hosp','LABEVENTS'),('icu','CHARTEVENTS')):
        path=_find(raw_dir,domain,table.lower())
        lookup=obsmap[table]
        target=set(lookup)
        buf=[]; linked_stays=set(); clean_stays=set()
        metrics=_metrics(len(cohort)); read=0
        for frame in _scan(path,('SUBJECT_ID','HADM_ID','ITEMID','CHARTTIME'),
                           ('STAY_ID','VALUE','VALUENUM','VALUEUOM','COMMENTS'),
                           size=size,progress=progress,metrics=metrics):
            read+=len(frame)
            selected=frame.loc[frame.ITEMID.map(_id).isin(target)].copy()
            audit[f'{table.lower()}_mapped_raw']+=len(selected)
            if selected.empty:continue
            for c in ('VALUE','VALUENUM','VALUEUOM','COMMENTS'):
                if c not in selected:selected[c]=np.nan
            if 'STAY_ID' in selected:
                selected=selected.rename(columns={'STAY_ID':'ICUSTAY_ID'})
            linked=shared.attach_stays(selected,cohort,'CHARTTIME')
            if linked.empty:continue
            linked_stays.update(linked.STAY.unique());metrics['linked_samples']=len(linked_stays)
            for r in linked.to_dict('records'):
                source_id=_id(r['ITEMID']); name=lookup[source_id]; recipe=recipes[name]
                val=r.get('VALUE'); num=r.get('VALUENUM'); unit=r.get('VALUEUOM')
                if pd.isna(num) and (pd.isna(val) or not str(val).strip()):
                    val=r.get('COMMENTS')
                if pd.isna(unit) or not str(unit).strip():
                    unit=item_units[table].get(source_id,'')
                cleaned=shared.classify_observation(val,num,unit,recipe)
                if cleaned is None:
                    audit['observation_rejected_unit_or_value']+=1;continue
                value,stdunit=cleaned
                h=float(r['HOURS'])
                buf.append({'STAY':r['STAY'],'HOURS':h,'NAME':name,
                            'FEATURE_TYPE':str(recipe.get('feature_type','')),
                            'VALUE':value,'STANDARD_UNIT':stdunit,
                            'SOURCE_TABLE':table,'SOURCE_ID':source_id})
                clean_stays.add(r['STAY'])
                first_hour[r['STAY']]=min(first_hour.get(r['STAY'],math.inf),h)
                shared._flush(sink,buf)
            metrics['clean_samples']=len(clean_stays)
        sink.write(buf)
        audit[f'{table.lower()}_raw_rows']=read
        audit[f'{table.lower()}_linked_stays']=len(linked_stays)
        audit[f'{table.lower()}_clean_stays']=len(clean_stays)
        print(f'    {table}: raw={read:,}, linked={len(linked_stays):,}/{len(cohort):,}, '
              f'clean={len(clean_stays):,}/{len(cohort):,} ICU stays',flush=True)


def administered_medications(raw_dir:Path, cohort:pd.DataFrame, medmap:dict, medcfg,
                             sink:shared.ParquetSink, size:int,audit:Counter,first_hour:dict,progress:bool):
    """Documented NWICU eMAR actions (NAME_ONLY, no inferred dose).

    NWICU source has no 'Administered' event_txt; previous code therefore
    deleted every record. Retain Applied and Confirmed as *documented eMAR
    action evidence*, not as verified physical dose delivery. The EVIDENCE
    field identifies both the raw status and its uncertain clinical semantics.
    Not Given and unknown states are always excluded. Prescriptions are not
    substituted for medication administration records.

    unified_medication_config currently fails closed for these NWICU statuses;
    preserve its standard-name mapping check, but use a NWICU-local status
    override rather than changing shared config (and other 7 databases).
    """
    path=_find(raw_dir,'hosp','emar')
    lookup={sid:name for (tab,kind,sid),name in medmap.items() if (tab,kind)==('EMAR','ORIGINAL_NAME')}
    if len(lookup)!=len(medmap):raise ValueError('NWICU medication IDs must be EMAR/ORIGINAL_NAME')
    metrics=_metrics(len(cohort));buf=[];linked_stays=set();clean_stays=set();read=0
    valid_status={'applied','confirmed'}
    for frame in _scan(path,('SUBJECT_ID','HADM_ID','CHARTTIME','MEDICATION','EVENT_TXT'),
                       ('EMAR_ID','EMAR_SEQ'),size=size,progress=progress,metrics=metrics):
        read+=len(frame)
        mapped=frame.loc[frame.MEDICATION.map(_norm).isin(lookup)].copy()
        audit['emar_mapped_raw']+=len(mapped)
        if mapped.empty:continue
        statuses=mapped.EVENT_TXT.map(_norm)
        for status,n in statuses.value_counts(dropna=False).items():
            audit[f'emar_mapped_status_{status or "MISSING"}']+=int(n)
        mapped=mapped.loc[statuses.isin(valid_status)].copy()
        if mapped.empty:continue
        linked=shared.attach_stays(mapped,cohort,'CHARTTIME')
        if linked.empty:continue
        linked_stays.update(linked.STAY.unique());metrics['linked_samples']=len(linked_stays)
        for r in linked.to_dict('records'):
            key=_norm(r['MEDICATION'])
            expected=lookup[key]
            # This uses the exact verified common medication mapping. The only
            # local override is the source-specific event_txt decision.
            source_concept=medcfg.SOURCE_MAPPING.get(('NWICU','EMAR','ORIGINAL_NAME',key))
            if source_concept!=expected:
                raise ValueError(f'NWICU medication config/mapping disagreement: {key}')
            status=_norm(r['EVENT_TXT'])
            if status not in valid_status:
                continue
            h=float(r['HOURS'])
            buf.append({'STAY':r['STAY'],'HOURS':h,'NAME':expected,
                        'ACTION':'KEEP_NAME_ONLY','VALUE':None,
                        'UNIT':None,'QUANTITY_TYPE':None,
                        'SOURCE_TABLE':'EMAR','SOURCE_ID':_token(r['MEDICATION']),
                        'EVIDENCE':f'nwicu_emar_{status}; recorded_action_not_dose_verified'})
            clean_stays.add(r['STAY'])
            first_hour[r['STAY']]=min(first_hour.get(r['STAY'],math.inf),h)
            audit[f'emar_retained_status_{status}']+=1
            shared._flush(sink,buf)
        metrics['clean_samples']=len(clean_stays)
    sink.write(buf)
    audit['emar_raw_rows']=read
    audit['emar_linked_stays']=len(linked_stays)
    audit['emar_clean_stays']=len(clean_stays)
    audit['emar_name_only_events']=audit['emar_retained_status_applied']+audit['emar_retained_status_confirmed']
    print(f'    EMAR: {audit["emar_name_only_events"]:,} qualified recorded actions '
          f'(Applied/Confirmed; actual dose NOT verified); '
          f'{len(clean_stays):,}/{len(cohort):,} ICU stays',flush=True)


def procedures(raw_dir:Path,cohort:pd.DataFrame,procmap:dict,proccfg,
               sink_event:shared.ParquetSink,sink_cont:shared.ParquetSink,
               size:int,audit:Counter,first_hour:dict,progress:bool):
    allowed={sid for (db,sid) in procmap if db=='NWICU'}
    if any(procmap[('NWICU',sid)]['PROCEDURE_TYPE']!='EVENT' for sid in allowed):
        raise ValueError('NWICU only has approved discrete procedure EVENTs; duration not approved')
    path=_find(raw_dir,'icu','procedureevents')
    metrics=_metrics(len(cohort));read=0;buf=[];linked_stays=set();clean_stays=set()
    for frame in _scan(path,('SUBJECT_ID','HADM_ID','STAY_ID','ITEMID','STARTTIME'),
                       ('ENDTIME','STATUSDESCRIPTION'),size=size,progress=progress,metrics=metrics):
        read+=len(frame)
        selected=frame.loc[frame.ITEMID.map(_id).isin(allowed)].copy()
        audit['procedure_mapped_raw']+=len(selected)
        if selected.empty:continue
        selected=selected.rename(columns={'STAY_ID':'ICUSTAY_ID'})
        linked=shared.attach_stays(selected,cohort,'STARTTIME')
        if linked.empty:continue
        linked_stays.update(linked.STAY.unique());metrics['linked_samples']=len(linked_stays)
        for r in linked.to_dict('records'):
            outcome=proccfg.normalize_procedure_record('NWICU',r,procmap,
                       subject_id=r['SUBJECT_ID'],stay_id=r['ICUSTAY_ID_linked'],
                       icu_intime=r['INTIME'],icu_outtime=r['OUTTIME'],source_table='procedureevents')
            if outcome is None:
                audit['procedure_rejected']+=1;continue
            h=float(r['HOURS'])
            buf.append({'STAY':r['STAY'],'HOURS':h,'NAME':outcome['NAME'],
                        'PROCEDURE_TYPE':'EVENT','END_HOURS':None,
                        'DURATION_HOURS':None,'SOURCE_ID':_id(r['ITEMID'])})
            clean_stays.add(r['STAY'])
            first_hour[r['STAY']]=min(first_hour.get(r['STAY'],math.inf),h)
            audit['procedure_event_rows']+=1
            shared._flush(sink_event,buf)
        metrics['clean_samples']=len(clean_stays)
    sink_event.write(buf)
    audit['procedure_raw_rows']=read
    audit['procedure_linked_stays']=len(linked_stays)
    audit['procedure_clean_stays']=len(clean_stays)
    print(f'    PROCEDUREEVENTS: {audit["procedure_event_rows"]:,} discrete events; '
          f'{len(clean_stays):,}/{len(cohort):,} ICU stays',flush=True)


def _date_only(s:Any) -> bool:
    t=_token(s)
    return bool(re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:[ T]00:00:00(?:\.0+)?)?',t))


def prescription_labels(raw_dir:Path,cohort:pd.DataFrame,rxmap:dict,label_dir:Path,
                        sink:shared.ParquetSink,size:int,audit:Counter,progress:bool) -> list[str]:
    # NDC (preserving zeros and hyphens) or exact ORIGINAL_NAME; no medication
    # administrations enter Rx labels and no drug orders enter Input.
    ndc={sid:name for (t,k,sid),name in rxmap.items() if k=='NDC'}
    original={sid:name for (t,k,sid),name in rxmap.items() if k=='ORIGINAL_NAME'}
    if len(ndc)+len(original)!=len(rxmap):
        raise ValueError('NWICU Rx map must have NDC or ORIGINAL_NAME identifiers')
    names=sorted(set(rxmap.values())); col_index={n:i for i,n in enumerate(names)}
    stay_index={s:i for i,s in enumerate(cohort.STAY)}
    outcome=np.zeros((len(cohort),len(names)),dtype=np.uint8)
    st=cohort[['SUBJECT_ID','HADM_ID','STAY','INTIME','OUTTIME']].copy()
    st['START_DAY']=st.INTIME.dt.normalize();st['END_DAY']=st.OUTTIME.dt.normalize()
    metrics=_metrics(len(cohort));read=0;buf=[];linked_stays=set();clean_stays=set()
    path=_find(raw_dir,'hosp','prescriptions')
    for frame in _scan(path,('SUBJECT_ID','HADM_ID','STARTTIME'),
                       ('NDC','DRUG','DRUG_NAME','STOPTIME','PHARMACY_ID'),
                       size=size,progress=progress,metrics=metrics):
        read+=len(frame)
        if 'NDC' not in frame and 'DRUG' not in frame and 'DRUG_NAME' not in frame:
            raise ValueError(f'{path}: missing NDC and drug name; cannot apply final Rx mapping')
        frame['NDC']=frame['NDC'] if 'NDC' in frame else ''
        if 'DRUG' not in frame:frame['DRUG']=frame['DRUG_NAME'] if 'DRUG_NAME' in frame else ''
        matched=frame.loc[frame.NDC.astype(str).str.strip().isin(ndc) | frame.DRUG.map(_norm).isin(original)].copy()
        audit['rx_mapped_raw']+=len(matched)
        if matched.empty:continue
        matched['SOURCE_ROW']=np.arange(len(matched))
        matched['PRECISION']=np.where(matched.STARTTIME.map(_date_only),'day','timestamp')
        matched.STARTTIME=shared.dt(matched.STARTTIME)
        matched.SUBJECT_ID=pd.to_numeric(matched.SUBJECT_ID,errors='coerce')
        matched.HADM_ID=pd.to_numeric(matched.HADM_ID,errors='coerce')
        matched=matched.dropna(subset=['STARTTIME','SUBJECT_ID','HADM_ID'])
        if matched.empty:continue
        joined=matched.merge(st,on=['SUBJECT_ID','HADM_ID'],how='inner')
        if joined.empty:continue
        day=joined.PRECISION.eq('day')
        mask=(day & joined.STARTTIME.dt.normalize().between(joined.START_DAY,joined.END_DAY)) | \
             (~day & joined.STARTTIME.between(joined.INTIME,joined.OUTTIME))
        joined=joined.loc[mask].copy()
        if joined.empty:continue
        # Only uniquely attributable ICU stays. One order mapped twice is not
        # replicated to two different ICU episodes.
        n=joined.groupby('SOURCE_ROW').STAY.transform('nunique')
        audit['rx_ambiguous_orders']+=int(joined.loc[n>1,'SOURCE_ROW'].nunique())
        joined=joined.loc[n==1].copy()
        linked_stays.update(joined.STAY.unique());metrics['linked_samples']=len(linked_stays)
        for r in joined.itertuples(index=False):
            drugname=_norm(r.DRUG);ndcval=_token(r.NDC)
            # NDC takes precedence only when it agrees with the NAME map.
            n1=ndc.get(ndcval);n2=original.get(drugname)
            if n1 and n2 and n1!=n2:
                audit['rx_conflicting_ndc_and_name']+=1;continue
            name=n1 or n2
            if name is None:continue
            outcome[stay_index[r.STAY],col_index[name]]=1
            clean_stays.add(r.STAY)
            buf.append({'STAY':r.STAY,'NAME':name,'SOURCE_TABLE':'PRESCRIPTIONS',
                        'NDC':ndcval,'DRUG_NAME':_token(r.DRUG),
                        'PRESCRIPTION_STARTTIME':shared._iso(r.STARTTIME),
                        'TIME_PRECISION':r.PRECISION})
            shared._flush(sink,buf)
        metrics['clean_samples']=len(clean_stays)
    sink.write(buf)
    frame=pd.DataFrame(outcome,columns=names)
    frame.insert(0,'STAY',cohort.STAY.to_numpy())
    frame.to_csv(label_dir/'medication_prescription_binary.csv',index=False)
    audit['prescriptions_raw_rows']=read
    audit['rx_positive_stay_drug_pairs']=int(outcome.sum())
    audit['rx_clean_stays']=len(clean_stays)
    print(f'    RX: {len(names)} drug classes; {int(outcome.sum()):,} positive stay-drug pairs',flush=True)
    return names


def phenotyping(raw_dir:Path,mapping_dir:Path,cohort:pd.DataFrame,label_dir:Path,
                audit:Counter,progress:bool) -> list[str]:
    with (mapping_dir/'core_disease_config_icd10.yaml').open(encoding='utf-8') as f:
        disease_cfg=yaml.safe_load(f)
    if not isinstance(disease_cfg,dict):raise ValueError('Invalid core_disease_config_icd10.yaml')
    names=[];by_icd9=defaultdict(set);by_icd10=defaultdict(set)
    for disease,cfg in disease_cfg.items():
        if not isinstance(cfg,dict) or cfg.get('use_in_benchmark',True) is False:continue
        names.append(str(disease))
        for x in cfg.get('codes',[]) or []:
            code=_norm_code(x)
            if code:by_icd9[code].add(str(disease))
        for x in cfg.get('icd10_codes',[]) or []:
            code=_norm_code(x)
            if code:by_icd10[code[:3]].add(str(disease))
    positive=defaultdict(set);read=0
    path=_find(raw_dir,'hosp','diagnoses_icd')
    for frame in _scan(path,('HADM_ID','ICD_CODE','ICD_VERSION'),('SUBJECT_ID',),
                       size=300_000,progress=progress):
        read+=len(frame)
        for hadm,code,version in frame[['HADM_ID','ICD_CODE','ICD_VERSION']].itertuples(index=False,name=None):
            if not _id(hadm) or not _token(code):continue
            cc=_norm_code(code);v=_token(version)
            matches=by_icd9.get(cc,()) if v in ('9','9.0') else \
                    by_icd10.get(cc[:3],()) if v in ('10','10.0') else ()
            if matches:positive[_id(hadm)].update(matches)
    rows=[]
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),
                  desc='Phenotyping ICU samples',unit='stays',disable=not progress,dynamic_ncols=True):
        present=positive.get(_id(r.HADM_ID),set())
        rows.append({'STAY':r.STAY,**{name:int(name in present) for name in names}})
    pd.DataFrame(rows,columns=['STAY',*names]).to_csv(label_dir/'phenotyping.csv',index=False)
    audit['diagnoses_icd_raw_rows']=read
    audit['phenotyping_stays']=len(rows)
    audit['phenotyping_classes']=len(names)
    return names


def temporal_labels(cohort:pd.DataFrame,first_hour:dict,label_dir:Path,sample_rate:float,
                    audit:Counter,los_sink:shared.ParquetSink,decomp_sink:shared.ParquetSink,
                    progress:bool):
    """48h hospital-mortality landmark, ICU LOS, 24h ICU-death forecast.

    For 24h decompensation, a zero is justified only if we can observe an
    entire subsequent 24-hour ICU risk window with no in-ICU death. A one
    requires precisely timed, source-confirmed ICU death in (t, t+24].
    Other times have Y_TRUE=NaN (not false negatives). The prediction
    landmark must also be within the hospital admission and strictly before
    any trusted death time. An ICU OUTTIME after hospital discharge invalidates
    both hourly task endpoints; those stays have no hourly outputs.
    """
    if sample_rate <= 0:
        raise ValueError('sample_rate must be > 0')
    mort=[];los_buf=[];decomp_buf=[]
    for r in tqdm(cohort.itertuples(index=False),total=len(cohort),
                  desc='LOS/decomp ICU samples',unit='stays',disable=not progress,dynamic_ncols=True):
        total_h=float(r.LOS_HOURS);first=first_hour.get(r.STAY,math.inf)
        hosp_y=r.IN_HOSPITAL_MORTALITY
        icu_y=r.IN_ICU_MORTALITY
        # Task is hospital mortality after the 48h ICU landmark, not a
        # death-within-48h task. Retain Y_TRUE=NaN for insufficient evidence.
        if total_h>=48 and first<=48:
            landmark=r.INTIME + pd.Timedelta(hours=48)
            inside_hospital=(pd.notna(r.ADMITTIME) and pd.notna(r.DISCHTIME) and
                             r.ADMITTIME<=landmark<=r.DISCHTIME)
            y=float(hosp_y) if pd.notna(hosp_y) and inside_hospital else np.nan
            if y==1.0 and pd.notna(r.DEATHTIME) and r.DEATHTIME<=landmark:
                y=np.nan
                audit['mortality_48h_death_before_or_at_landmark']+=1
            if not inside_hospital:
                audit['mortality_48h_landmark_outside_hospital']+=1
            mort.append({'STAY':r.STAY,'PERIOD_LENGTH_HOURS':48.0,'Y_TRUE':y})
        if not math.isfinite(first):
            audit['stays_without_any_input']+=1
            continue
        # A reliable end-of-ICU timestamp is required for true LOS and for
        # a fully observed 24h ICU-death risk window. In particular, do not
        # treat OUTTIME > DISCHTIME as a valid clinical discharge endpoint.
        if not bool(r.ICU_HOSPITAL_INTERVAL_OK):
            audit['hourly_stays_excluded_invalid_icu_hospital_interval']+=1
            continue
        death_h=((r.DEATHTIME-r.INTIME).total_seconds()/3600
                 if bool(r.DEATH_TIME_TRUSTED) and pd.notna(r.DEATHTIME) else None)
        # Hospital registration can lag ICU intake: keep the stay, but never
        # create prediction landmarks prior to the hospital admission.
        hospital_start_h=max(0.0,(r.ADMITTIME-r.INTIME).total_seconds()/3600)
        exact_icu_death=(pd.notna(icu_y) and float(icu_y)==1.0 and death_h is not None)
        assured_no_icu_death=(pd.notna(icu_y) and float(icu_y)==0.0)
        for t in np.arange(0.0,total_h,sample_rate):
            t=float(round(t,4))
            if t<=4.0 or t<=first:continue
            if t < hospital_start_h:
                audit['hourly_rows_excluded_before_hospital_admit']+=1
                continue
            # Even if administrative ICU OUTTIME is much later, a timestamp
            # backed by trustworthy death evidence ends all prediction points.
            # This applies to LOS *and* decompensation, including ICU-death-
            # unresolved cases with otherwise trusted hospital death time.
            if death_h is not None and t >= death_h:
                audit['hourly_rows_excluded_at_or_after_trusted_death']+=1
                continue
            los_buf.append({'STAY':r.STAY,'PERIOD_LENGTH_HOURS':t,
                            'Y_TRUE':round(total_h-t,4)})
            shared._flush(los_sink,los_buf)
            y=np.nan
            if exact_icu_death and 0.0 < death_h-t <= 24.0:
                y=1.0
            elif (exact_icu_death and t+24.0 <= death_h and t+24.0 <= total_h):
                y=0.0
            elif assured_no_icu_death and t+24.0 <= total_h:
                y=0.0
            if pd.isna(y):
                audit['decomp_hourly_missing_rows']+=1
            elif y==1.0:
                audit['decomp_hourly_positive_rows']+=1
            else:
                audit['decomp_hourly_negative_rows']+=1
            decomp_buf.append({'STAY':r.STAY,'PERIOD_LENGTH_HOURS':t,'Y_TRUE':y})
            shared._flush(decomp_sink,decomp_buf)
    los_sink.write(los_buf);decomp_sink.write(decomp_buf)
    pd.DataFrame(mort,columns=['STAY','PERIOD_LENGTH_HOURS','Y_TRUE']).to_csv(
        label_dir/'mortality_48h.csv',index=False)
    audit['mortality_48h_samples']=len(mort)
    audit['mortality_48h_positive']=sum(r['Y_TRUE']==1.0 for r in mort)
    audit['mortality_48h_negative']=sum(r['Y_TRUE']==0.0 for r in mort)
    audit['mortality_48h_missing']=sum(pd.isna(r['Y_TRUE']) for r in mort)
    audit['los_hourly_rows']=los_sink.total
    audit['decomp_hourly_rows']=decomp_sink.total
    audit['decomp_hourly_labeled_rows']=(audit['decomp_hourly_positive_rows']+
                                        audit['decomp_hourly_negative_rows'])
    if audit['decomp_hourly_positive_rows'] == 0:
        print('    WARNING: NWICU decompensation has zero valid positives after strict timing checks',flush=True)


def validate(raw_dir:Path,mapping_dir:Path):
    for domain,name in (('hosp','patients'),('hosp','admissions'),('icu','icustays'),
                        ('hosp','diagnoses_icd'),('hosp','d_labitems'),('icu','d_items'),
                        ('hosp','labevents'),('icu','chartevents'),('hosp','emar'),
                        ('hosp','prescriptions'),('icu','procedureevents')):
        _find(raw_dir,domain,name)
    for name in ('Mapping_observation.csv','Mapping_medication.csv','Mapping_medication_label.csv',
                 'Mapping_procedure.csv','unified_feature_config.py',
                 'unified_medication_config.py','procedure_config.py','core_disease_config_icd10.yaml'):
        shared.required_file(mapping_dir,name)


def run(*,raw_dir:Path,mapping_dir:Path,output_dir:Path,seed:int=42,
        train_ratio:float=.8,split_unit:str='stay',chunk_size:int=300_000,
        sample_rate:float=1.0,force:bool=False,progress:bool=True)->None:
    raw_dir,mapping_dir,output_dir=map(Path,(raw_dir,mapping_dir,output_dir))
    validate(raw_dir,mapping_dir)
    oc=shared.load_module(mapping_dir/'unified_feature_config.py','harmoicu_nwicu_obs')
    mc=shared.load_module(mapping_dir/'unified_medication_config.py','harmoicu_nwicu_med')
    pc=shared.load_module(mapping_dir/'procedure_config.py','harmoicu_nwicu_proc')
    recipes=getattr(oc,'FEATURE_RECIPES',None)
    if not isinstance(recipes,dict):raise ValueError('unified_feature_config.py must export FEATURE_RECIPES')
    obsmap,units,issues=load_observation_map(mapping_dir/'Mapping_observation.csv',
                                             _find(raw_dir,'hosp','d_labitems'),
                                             _find(raw_dir,'icu','d_items'))
    missing=set(name for tab in obsmap.values() for name in tab.values())-set(recipes)
    if missing:raise ValueError(f'NWICU mapped observation missing FEATURE_RECIPES: {sorted(missing)}')
    medmap=load_medmap(mapping_dir/'Mapping_medication.csv','NWICU_SOURCE_IDENTIFIERS',{'EMAR'})
    rxmap=load_medmap(mapping_dir/'Mapping_medication_label.csv','NWICU_SOURCE_IDENTIFIERS',{'PRESCRIPTIONS'})
    procmap=pc.load_mapping(mapping_dir/'Mapping_procedure.csv')
    _verify_config(medmap,mc)
    if output_dir.exists() and not force:
        raise RuntimeError(f'Output already exists: {output_dir}; use --force to replace')
    tmp=output_dir.with_name(output_dir.name+'__INCOMPLETE')
    if tmp.exists():
        if not force:raise RuntimeError(f'Incomplete output exists: {tmp}; use --force to restart')
        shutil.rmtree(tmp)
    inp,lab,spl,aud=(tmp/x for x in ('Input','Label','Split','Audit'))
    for folder in (inp,lab,spl,aud):folder.mkdir(parents=True,exist_ok=True)
    sinks={
        'observation':shared.ParquetSink(inp/'observations.parquet',shared.INPUT_OBS_SCHEMA),
        'medication':shared.ParquetSink(inp/'medications.parquet',shared.INPUT_MED_SCHEMA),
        'procedure_event':shared.ParquetSink(inp/'procedure_events.parquet',shared.INPUT_PROC_SCHEMA),
        'procedure_continuous':shared.ParquetSink(inp/'procedure_continuous.parquet',shared.INPUT_PROC_SCHEMA),
        'prescription_source':shared.ParquetSink(lab/'prescription_events.parquet',RX_SCHEMA),
        'los':shared.ParquetSink(lab/'los_hourly.parquet',shared.TEMPORAL_LABEL_SCHEMA),
        'decomp':shared.ParquetSink(lab/'decompensation_hourly.parquet',shared.TEMPORAL_LABEL_SCHEMA),
    }
    audit=Counter()
    try:
        print('\n[Stage 1/8] Cohort, six static inputs, random ICU-stay split',flush=True)
        c,all_icu=cohort(raw_dir,audit,progress)
        if c.empty:raise RuntimeError('No eligible NWICU ICU stays (18<=AGE<150)')
        parts=shared.make_split(c,seed=seed,ratio=train_ratio,unit=split_unit)
        parts.to_csv(spl/'train_test.csv',index=False)
        for group in ('train','test'):
            parts.loc[parts.PARTITION.eq(group)].to_csv(spl/f'{group}_stays.csv',index=False)
        audit['train_stays']=int(parts.PARTITION.eq('train').sum())
        audit['test_stays']=int(parts.PARTITION.eq('test').sum())
        shared.save_input_static(c,inp,aud)
        (c.groupby(['DEATH_EVIDENCE_REASON','DEATH_EVIDENCE'], dropna=False)
            .size().rename('N_STAYS').reset_index().to_csv(aud/'death_evidence_summary.csv',index=False))
        # Numeric clock offsets allow a fast, output-only Label audit. Keep
        # these outcome/time values exclusively under Audit, NEVER as Input.
        death_audit = c[['STAY','DEATH_EVIDENCE','DEATH_EVIDENCE_REASON',
                         'IN_HOSPITAL_MORTALITY','IN_ICU_MORTALITY',
                         'DEATH_TIME_TRUSTED','ICU_START_BEFORE_HOSPITAL',
                         'ICU_END_AFTER_HOSPITAL','ICU_HOSPITAL_INTERVAL_OK',
                         'LOS_HOURS']].copy()
        death_audit['HOSPITAL_START_HOURS'] = (
            (c.ADMITTIME-c.INTIME).dt.total_seconds()/3600).clip(lower=0)
        death_audit['HOSPITAL_END_HOURS'] = (
            c.DISCHTIME-c.INTIME).dt.total_seconds()/3600
        death_audit['REPORTED_DEATH_HOURS'] = (
            c.DEATHTIME-c.INTIME).dt.total_seconds()/3600
        death_audit['TRUSTED_DEATH_HOURS'] = death_audit['REPORTED_DEATH_HOURS'].where(
            c.DEATH_TIME_TRUSTED, np.nan)
        death_audit.to_csv(aud/'death_evidence_by_stay_NOT_INPUT.csv',index=False)
        if audit['death_evidence_hospital_positive'] == 0:
            raise RuntimeError('NWICU no confirmed hospital-death cases after evidence filtering; stop before reading dynamic files')
        print(f'    {len(c):,} eligible ICU stays; train={audit["train_stays"]:,}, test={audit["test_stays"]:,}',flush=True)
        print('\n[Stage 2/8] ICD-9/ICD-10 phenotyping',flush=True)
        diseases=phenotyping(raw_dir,mapping_dir,c,lab,audit,progress)
        print('\n[Stage 3/8] ICU readmission: 48h/7d/14d/30d (within recorded data)',flush=True)
        shared.make_readmission(c,all_icu,lab,progress=progress)
        first_hour={}
        print('\n[Stage 4/8] LABEVENTS and CHARTEVENTS observations',flush=True)
        observations(raw_dir,c,obsmap,units,recipes,sinks['observation'],chunk_size,audit,first_hour,progress)
        print('\n[Stage 5/8] EMAR recorded Applied/Confirmed events, NAME ONLY',flush=True)
        administered_medications(raw_dir,c,medmap,mc,sinks['medication'],chunk_size,audit,first_hour,progress)
        print('\n[Stage 6/8] Strict discrete ICU procedures; no continuous treatments',flush=True)
        procedures(raw_dir,c,procmap,pc,sinks['procedure_event'],sinks['procedure_continuous'],
                   chunk_size,audit,first_hour,progress)
        print('\n[Stage 7/8] ICU-window prescriptions (LABEL ONLY)',flush=True)
        rx_names=prescription_labels(raw_dir,c,rxmap,lab,sinks['prescription_source'],chunk_size,audit,progress)
        print('\n[Stage 8/8] Mortality 48h, true LOS, timestamp-dependent decompensation',flush=True)
        temporal_labels(c,first_hour,lab,sample_rate,audit,sinks['los'],sinks['decomp'],progress)
        if audit['emar_name_only_events'] == 0:
            raise RuntimeError('NWICU still has zero qualified eMAR actions; inspect mapped status and ICU time overlap')
        if audit['mortality_48h_positive'] == 0:
            raise RuntimeError('NWICU mortality_48h has zero confirmed positive cases; inspect death evidence and landmark eligibility')
        if audit['decomp_hourly_positive_rows'] == 0:
            raise RuntimeError('NWICU decompensation has zero trusted 24h ICU-death positives; do not silently publish all-negative labels')
        for sink in sinks.values():sink.close()
        shared.write_procedure_duration_summary(inp/'procedure_continuous.parquet',
                                                inp/'procedure_continuous_duration_by_stay.csv')
        pd.DataFrame(issues,columns=['NAME','SOURCE','REASON']).to_csv(aud/'unresolved_observation_mapping.csv',index=False)
        audit['obs_dictionary_unresolved_items']=len(issues)
        audit['mapped_observation_concepts']=len(set(x for t in obsmap.values() for x in t.values()))
        summary={
            'database':'NWICU','source_dir':str(raw_dir),'mapping_dir':str(mapping_dir),
            'age_policy':'anchor_age + (ICU intime.year - anchor_year); 18 <= AGE < 150',
            'sample_definition':'one distinct stay_id, multiple ICU stays per hadm included; ICU transfers retained',
            'static_features':['AGE','GENDER','RACE_ETHNICITY','ADMISSION_TYPE','ICU_TYPE','PRIOR_ICU_STAYS'],
            'medication_input':'NWICU EMAR Applied/Confirmed recorded actions, NAME_ONLY, dose not verified; Not Given removed',
            'prescription_label':'NWICU PRESCRIPTIONS NDC / ORIGINAL_NAME; order label only',
            'phenotype_definition':'ICD-9 exact / ICD-10 first 3 characters; admission-level diagnoses',
            'mortality_definition':'EXPIRED discharge supported by consistent hospital-death timing; explicit survival discharge without contrary evidence; conflicts and EXPIRED - HOSPICE missing',
            'decomp_definition':'ICU death in next 24h; positive requires trustworthy non-midnight timestamp within a valid hospital-overlapping ICU interval; zero requires complete observed next-24h ICU window; no prediction at/after trusted death or before hospital admission; otherwise Y_TRUE null',
            'temporal_boundary_policy':'For hourly LOS and decomp, ICU OUTTIME must be <= hospital DISCHTIME and ICU/hospital intervals must overlap; early ICU intake is allowed but pre-admission prediction times are excluded; timestamps at/after trusted death are excluded; 48h hospital mortality has separate hospital landmark safeguards',
            'procedure_definition':'NWICU 8 approved discrete EVENT items; continuous treatments empty by mapping',
            'readmission_definition':'observed same-database next ICU stays only, other hospitals not captured',
            'split_policy':f'random {split_unit}, {train_ratio:.0%}/{1-train_ratio:.0%}, seed={seed}, no label stratification',
            'split_warning':'stay split can put repeated same-patient ICU admissions in both partitions' if split_unit=='stay' else '',
            'mapping_observation_concepts':audit['mapped_observation_concepts'],
            'phenotyping_classes':len(diseases),'prescription_classes':len(rx_names),
            'parquet_rows':{k:s.total for k,s in sinks.items()},
            'counts':dict(sorted(audit.items())),
        }
        (aud/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
        pd.DataFrame(sorted(audit.items()),columns=['METRIC','COUNT']).to_csv(aud/'counts.csv',index=False)
        (aud/'README.txt').write_text(
            'NWICU Stage1: sources NW_HOSP/ICU; all different stay_id retained.\n'
            'INPUT: static, cleaned clinical observations, NWICU EMAR Applied/Confirmed action records (name-only; dose unverified), discrete procedures.\n'
            'LABEL: evidence-gated hospital mortality 48h, true ICU LOS, ICU death in next 24h with missingness, ICU readmission, Rx orders.\n'
            'TIME POLICY: invalid ICU exit after hospital discharge has no hourly labels; no hourly prediction before hospital admission or at/after trusted death.\n'
            'NO separate procedure recommendation labels in Stage1. NO continuous NWICU treatments in approved Mapping.\n'
            'Source death timestamps and identifiers in Audit/cohort_metadata_NOT_INPUT.csv MUST NOT be used as model inputs.\n',
            encoding='utf-8')
        if output_dir.exists():shutil.rmtree(output_dir)
        tmp.rename(output_dir)
        print(f'\n[DONE] NWICU Stage1: {len(c):,} stays; train {audit["train_stays"]:,}, '
              f'test {audit["test_stays"]:,}\n[DONE] Output: {output_dir}',flush=True)
    except Exception:
        for sink in sinks.values():
            try:sink.close()
            except Exception:pass
        print(f'[FAILED] Intermediate files remain at {tmp}; use --force to rerun',flush=True)
        raise
