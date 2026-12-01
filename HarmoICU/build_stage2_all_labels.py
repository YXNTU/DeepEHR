#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build ALL eight HarmoICU Stage2 Label task groups from scratch.

IMPORTANT FINAL TASK DEFINITIONS
--------------------------------
Input: existing compressed Stage2 INPUT, dynamic events 0 <= HOURS < 168.
       Model context for EVERY task is 0 <= HOURS < 48. Only stays with
       >=1 readable pre-48h dynamic event can be selected.
       This program DOES NOT create or change INPUT.

A1 Mortality: existing Stage1 48h-landmark in-hospital mortality label.
A2 LOS: alive at ICU exit AND ICU LOS > 48h; remaining ICU hours from 48h,
        six categories with upper bounds 24,48,72,120,168,+inf; omit SICDB.
A3 Phenotyping: 42 independent binary diseases (exclude the zero-positive
        legacy 'Respiratory distress syndrome').
A4 ICU Readmission: five classes from ICU discharge; conservative 'no return
        within 30d' ONLY when next known ICU admission was > 720 hours later.
D2 Medication: actual NEW PRESCRIPTION ORDER in [48h,min(168h,ICU exit));
        1 if >=1 such order of this ATC3 class, 0 if none observed in a
        sufficiently covered prescription source, unknown if temporal ambiguity.
        ICU LOS STRICTLY > 72h; use all available pre-48h INPUT, including MED.
        Exclude 8 previously-agreed categories and any category with only 0s
        or only 1s in the supervised data. Optional stricter filtering can
        require both classes in each train/test split. This is multi-label binary prediction, NOT
        48-72h prediction and NOT entire-stay prescription prediction.

C1 Imputation: ICU LOS>48h, >=10 valid distinct OBS time/type targets within
       [0,48h), exactly 10 results masked; all duplicates at masked keys hidden.
C2 Forecasting: ICU LOS>48h, >=10 valid future OBS targets in
       [48h,min(168h,ICU exit)), exactly 10 results predicted. Only Stage2 INPUT.
D1 Procedure: ICU LOS>72h, 5 selected discrete PROC categories in
       [48h,min(168h,ICU exit)), multi-label 0/1; NO CONT targets.

IMPORTANT: Stage2 MED represents documented medication administration/input,
NOT prescription orders. To preserve D2's agreed prescription semantics,
D2 reads Stage1 Label/prescription_events.parquet (but caps at 168h).
A1-A4 read Stage1 outcome labels/metadata. C1/C2/D1 DO NOT read Stage1
observations or procedure events. No prior Stage2data/LABEL files are needed.

Rx negative caveat: an absence of a recorded prescription can be interpreted
as 0 only in a source with reasonably complete timestamped prescription data.
By default, the audited MIMIC4/eICU/NWICU are the candidate sources; require
>=1 precise mapped prescription for stay-level evidence. This is an explicit
coverage *assumption*, not verified complete follow-up. Audit before using in
high-stakes clinical claims. Day-only orders overlapping the after-48 window
are UNKNOWN for their drug class (positive exact orders take precedence).

Input layout:
  Stage1data/<DB>/Input/static.csv
  Stage1data/<DB>/Split/train_test.csv
  Stage1data/<DB>/Audit/cohort_metadata_NOT_INPUT.csv
  Stage1data/<DB>/Label/mortality_48h.csv
  Stage1data/<DB>/Label/los_hourly.parquet
  Stage1data/<DB>/Label/phenotyping.csv
  Stage1data/<DB>/Label/icu_readmission.csv
  Stage1data/<DB>/Label/prescription_events.parquet
  Stage2data/train_test.csv
  Stage2data/INPUT/{event_types.csv,manifest.json,events/part-*.parquet}
  mapping/Mapping_medication_ATC3.csv

Only pyarrow.parquet. NO pyarrow.dataset, to avoid the previously blocked
Windows _dataset DLL. Outputs only task label CSVs and audit/metadata files.
Never re-splits train/test, and never changes Stage1 or Stage2 INPUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

DBS = ('MIMIC3', 'MIMIC4', 'EHRSHOT', 'eICU', 'HIRID', 'INSPIRE', 'NWICU', 'SICDB')
CUTOFF_H = 48.0
MED_MIN_LOS_H = 72.0    # strictly greater than 72 hours
LOS_EDGES = [24., 48., 72., 120., 168.]
LOS_NAMES = ['<=24h', '24-48h', '48-72h', '72-120h', '120-168h', '>168h']
READM_COLS = ['READMISSION_48h', 'READMISSION_7d',
              'READMISSION_14d', 'READMISSION_30d']
READM_PATTERNS = np.array([[1,1,1,1], [0,1,1,1], [0,0,1,1],
                           [0,0,0,1], [0,0,0,0]], dtype=np.int8)
READM_NAMES = ['<=48h', '48h-7d', '7d-14d', '14d-30d', 'NO_RETURN_30d']
EXCLUDE_PHENO = {'Respiratory distress syndrome'}
EXCLUDE_MED = {'A06A', 'A10A', 'D01A', 'J05A',
               'N02A', 'N02B', 'R03A', 'R03B'}
DEFAULT_RX_SOURCES = ('MIMIC4', 'eICU', 'NWICU')


def stop(msg):
    raise RuntimeError(msg)


def json_numpy_default(value):
    """Convert NumPy scalars/arrays inside report diagnostics for stdlib json."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def numeric(v):
    return pd.to_numeric(v, errors='coerce')


def norm_stay(v):
    return v.astype('string').str.strip()


def csv_file(path, *, columns=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    # String STAY and its textual identifier must never be coerced to float.
    opt = {'encoding': 'utf-8-sig', 'low_memory': False,
           'dtype': {'STAY': str}}
    if columns is not None:
        opt['usecols'] = lambda c: c in columns
    return pd.read_csv(path, **opt)


def unique_stays(frame, where):
    if 'STAY' not in frame:
        stop(f'{where}: STAY not found')
    frame = frame.copy()
    frame['STAY'] = norm_stay(frame.STAY)
    if frame.STAY.isna().any() or frame.STAY.duplicated().any():
        stop(f'{where}: null or duplicate STAY; refusing ambiguous labels')
    return frame.set_index('STAY', drop=False)


def parquet_file(path):
    try:
        import pyarrow.parquet as pq
        return pq.ParquetFile(str(path))
    except (ImportError, OSError) as e:
        raise RuntimeError(
            'pyarrow.parquet is unavailable. The previous Windows _dataset DLL '
            'problem is avoided by this script, but a blocked _parquet DLL '
            'still requires a trusted/approved environment: ' + str(e)
        ) from e


def parquet_batches(path, columns, batch_size):
    pf = parquet_file(path)
    missing = set(columns) - set(pf.schema_arrow.names)
    if missing:
        stop(f'{path}: missing Parquet fields: {sorted(missing)}')
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns,
                                 use_threads=True):
        if batch.num_rows:
            yield batch.to_pandas()


def load_registry(file):
    d = pd.read_csv(file, encoding='utf-8-sig', dtype=str,
                    keep_default_na=False)
    required = {'SAMPLE_ID','SOURCE_DB','SOURCE_STAY','PARTITION'}
    if not required.issubset(d):
        stop(f'Registry requires {sorted(required)}')
    d = d[['SAMPLE_ID','SOURCE_DB','SOURCE_STAY','PARTITION']].copy()
    d['SAMPLE_ID'] = pd.to_numeric(d.SAMPLE_ID, errors='raise').astype('int64')
    d['SOURCE_DB'] = d.SOURCE_DB.str.strip()
    d['SOURCE_STAY'] = d.SOURCE_STAY.str.strip()
    d['SPLIT'] = d.PARTITION.str.strip().str.upper()
    d.drop(columns=['PARTITION'], inplace=True)
    if (d.SAMPLE_ID.le(0).any() or d.SAMPLE_ID.duplicated().any() or
            d.duplicated(['SOURCE_DB','SOURCE_STAY']).any() or
            not d.SPLIT.isin(['TRAIN','TEST']).all()):
        stop('Invalid/duplicated identifiers or splits in Stage2 registry')
    return d


def input_fingerprint(registry_path, input_root):
    root = Path(input_root)
    paths = sorted((root/'events').glob('part-*.parquet'))
    static_paths = [Path(registry_path), root/'manifest.json', root/'event_types.csv']
    for f in static_paths:
        if not f.is_file():
            raise FileNotFoundError(f)
    if not paths:
        stop(f'No compressed Stage2 events found at {root/"events"}')
    h = hashlib.sha256()
    for p in [*static_paths, *paths]:
        stat = p.stat()
        h.update(f'{p.resolve()}|{stat.st_size}|{stat.st_mtime_ns}\n'.encode('utf-8'))
    return h.hexdigest(), paths


def cached_nonempty(cache, fp, permitted):
    if not cache.exists():
        return None
    with cache.open('r', encoding='utf-8-sig') as f:
        first = f.readline().strip()
    if first != f'# fingerprint={fp}':
        return None
    d = pd.read_csv(cache, encoding='utf-8-sig', comment='#')
    if list(d.columns) != ['SAMPLE_ID']:
        return None
    a = set(pd.to_numeric(d.SAMPLE_ID, errors='raise').astype('int64'))
    if not a.issubset(permitted):
        return None
    return a


def exact_nonempty(registry, registry_path, input_root, out, batch_size,
                   alternate_caches, force):
    fingerprint, paths = input_fingerprint(registry_path, input_root)
    permitted = set(registry.SAMPLE_ID)
    cache_paths = [out/'Nonempty_Input_48h.csv', *alternate_caches]
    if not force:
        for p in cache_paths:
            if p.is_file():
                result = cached_nonempty(p, fingerprint, permitted)
                if result is not None:
                    print(f'[INPUT] Reused verified cache ({len(result):,}): {p}', flush=True)
                    return result
    dic = pd.read_csv(Path(input_root)/'event_types.csv',
                      encoding='utf-8-sig', usecols=['EVENT_ID', 'TYPE'])
    cont_ids = dic.loc[dic.TYPE.eq('CONT'), 'EVENT_ID'].astype('int64').to_numpy()
    ids = set()
    for file in tqdm(paths, desc='Scan actual nonempty INPUT [0,48h)', unit='part'):
        for block in parquet_batches(file, ['SAMPLE_ID','HOURS','EVENT_ID','VALUE'], batch_size):
            hours = numeric(block.HOURS).to_numpy(dtype='float64')
            event = numeric(block.EVENT_ID).to_numpy(dtype='float64')
            value = numeric(block.VALUE).to_numpy(dtype='float64')
            valid = np.isfinite(hours) & (hours >= 0.) & (hours < CUTOFF_H)
            continuing = np.isin(event, cont_ids) & (
                ~np.isfinite(value) | (hours + value > CUTOFF_H))
            valid &= ~continuing
            if valid.any():
                ids.update(block.loc[valid, 'SAMPLE_ID'].astype('int64').unique().tolist())
    if not ids.issubset(permitted):
        stop('INPUT contains SAMPLE_ID absent from Stage2 train_test.csv')
    # The cache is optional side output; it avoids rescanning all INPUT shards.
    cache = out/'Nonempty_Input_48h.csv'
    with cache.open('w', encoding='utf-8-sig', newline='') as f:
        f.write(f'# fingerprint={fingerprint}\nSAMPLE_ID\n')
        for sid in sorted(ids):
            f.write(str(sid)+'\n')
    print(f'[INPUT] Nonempty: {len(ids):,}/{len(permitted):,}', flush=True)
    return ids


def cohort_by_source(root, registry, db, nonempty):
    base = Path(root)/db
    static_file = base/'Input/static.csv'
    split_file = base/'Split/train_test.csv'
    meta_file = base/'Audit/cohort_metadata_NOT_INPUT.csv'
    for p in (static_file, split_file, meta_file):
        if not p.is_file():
            raise FileNotFoundError(p)
    st = unique_stays(csv_file(static_file, columns={'STAY'}), static_file)
    sp = unique_stays(csv_file(split_file, columns={'STAY','PARTITION'}), split_file)
    meta = unique_stays(csv_file(meta_file, columns={
        'STAY','LOS_HOURS','IN_ICU_MORTALITY','INTIME','DEATH_HOURS'}), meta_file)
    if 'PARTITION' not in sp or 'LOS_HOURS' not in meta:
        stop(f'{db}: critical Stage1 cohort fields absent')
    d = registry[registry.SOURCE_DB.eq(db)].copy()
    if not set(d.SOURCE_STAY).issubset(set(st.index)):
        stop(f'{db}: Stage2 registry contains STAY absent from Stage1 Input/static')
    if not set(d.SOURCE_STAY).issubset(set(sp.index)):
        stop(f'{db}: Stage2 registry contains STAY absent from Stage1 Split')
    partition = sp.PARTITION.reindex(d.SOURCE_STAY).astype(str).str.upper().to_numpy()
    if not np.array_equal(partition, d.SPLIT.to_numpy()):
        stop(f'{db}: Stage1 and Stage2 Train/Test inconsistent')
    d = d[d.SAMPLE_ID.isin(nonempty)].copy()
    meta_cols = [x for x in ('LOS_HOURS','IN_ICU_MORTALITY','INTIME','DEATH_HOURS') if x in meta]
    info = meta[meta_cols].reindex(d.SOURCE_STAY).reset_index(drop=True)
    for c in meta_cols:
        d[c] = info[c].to_numpy()
    d['LOS_HOURS'] = numeric(d.LOS_HOURS)
    d['IN_ICU_MORTALITY'] = numeric(d['IN_ICU_MORTALITY']) if 'IN_ICU_MORTALITY' in d else np.nan
    d['INTIME'] = pd.to_datetime(d.INTIME, errors='coerce', utc=True) if 'INTIME' in d else pd.NaT
    return d.set_index('SOURCE_STAY', drop=False)


def make_table(d, y=None):
    # The only cross-task identifiers; never duplicate the actual input events.
    res = d[['SAMPLE_ID','SPLIT','SOURCE_DB']].copy()
    if y is not None:
        res['LABEL'] = y.reindex(d.index).to_numpy()
    return res.sort_values('SAMPLE_ID').reset_index(drop=True)


def binary_values(s):
    n = numeric(s)
    return n.where(n.isin([0,1])).astype('Int8')


def make_mortality(base, c):
    f = Path(base)/'Label/mortality_48h.csv'
    raw = csv_file(f)
    if 'PERIOD_LENGTH_HOURS' in raw:
        raw = raw[numeric(raw.PERIOD_LENGTH_HOURS).sub(48).abs().lt(1e-5)]
    if not {'STAY','Y_TRUE'}.issubset(raw):
        stop(f'{f}: missing STAY or Y_TRUE')
    raw = unique_stays(raw, f)
    y = binary_values(raw.Y_TRUE.reindex(c.index))
    return make_table(c.loc[y.notna()], y[y.notna()])


def make_los(base, db, c, batch_size):
    if db == 'SICDB':
        return make_table(c.iloc[:0], pd.Series(dtype='Int8'))
    eligible = c[c.LOS_HOURS.gt(48.) & c.IN_ICU_MORTALITY.eq(0)].copy()
    if eligible.empty:
        return make_table(eligible, pd.Series(dtype='Int8'))
    f = Path(base)/'Label/los_hourly.parquet'
    if not f.is_file():
        raise FileNotFoundError(f)
    per_stay = {}
    for block in parquet_batches(f, ['STAY','PERIOD_LENGTH_HOURS','Y_TRUE'], batch_size):
        mask = numeric(block.PERIOD_LENGTH_HOURS).sub(48).abs().lt(1e-5)
        for stay, val in block.loc[mask, ['STAY','Y_TRUE']].itertuples(index=False, name=None):
            stay = str(stay).strip()
            if stay not in eligible.index:
                continue
            if stay in per_stay:
                stop(f'{db}: duplicate LOS 48h target on stay {stay}')
            per_stay[stay] = val
    remaining = numeric(pd.Series(per_stay, dtype='object')).reindex(eligible.index)
    good = remaining.notna() & remaining.gt(0) & np.isfinite(remaining)
    eligible = eligible.loc[good]
    labels = np.searchsorted(LOS_EDGES, remaining.loc[good].to_numpy(dtype='float64'), side='left')
    y = pd.Series(labels, index=eligible.index, dtype='Int8')
    return make_table(eligible, y)


def make_phenotyping(base, c):
    f = Path(base)/'Label/phenotyping.csv'
    raw = unique_stays(csv_file(f), f)
    labels = sorted(set(raw.columns)-{'STAY'}-EXCLUDE_PHENO)
    if len(labels) != 42:
        stop(f'{f}: expected 42 nonexcluded diseases, got {len(labels)}')
    temp = raw[labels].reindex(c.index)
    for name in labels:
        temp[name] = binary_values(temp[name])
    valid = temp.notna().any(axis=1)
    base_table = make_table(c.loc[valid])
    # Both frames were in cohort order until base_table sorted; join by ID.
    mapping = pd.Series(c.SAMPLE_ID.to_numpy(), index=c.index)
    temp.index = mapping.to_numpy()
    temp.index.name = 'SAMPLE_ID'
    temp = temp.reindex(base_table.SAMPLE_ID.to_numpy()).reset_index(drop=True)
    for name in labels:
        base_table[name] = temp[name].to_numpy()
    return base_table, labels


def classify_readmission(d):
    values = d[READM_COLS].apply(numeric).to_numpy(dtype='float64')
    known = np.isfinite(values) & np.isin(values,[0.,1.])
    compatible = np.all(~known[:,None,:] |
                        (values[:,None,:] == READM_PATTERNS[None,:,:]), axis=2)
    n = compatible.sum(axis=1)
    idx = np.where(n == 1, compatible.argmax(axis=1), -1)
    return idx


def make_readmission(base, c):
    f = Path(base)/'Label/icu_readmission.csv'
    raw = unique_stays(csv_file(f), f)
    for name in READM_COLS:
        if name not in raw:
            raw[name] = np.nan
    eligible = c[c.IN_ICU_MORTALITY.eq(0) & c.LOS_HOURS.gt(0)].copy()
    if eligible.empty:
        return make_table(eligible, pd.Series(dtype='Int8'))
    x = raw.reindex(eligible.index)
    if 'ELIGIBLE' in x:
        mask = numeric(x.ELIGIBLE).eq(1)
        eligible, x = eligible.loc[mask], x.loc[mask]
    if eligible.empty:
        return make_table(eligible, pd.Series(dtype='Int8'))
    cls = classify_readmission(x)
    # 30d absence needs a known *next* ICU event later than 720h.
    next_h = numeric(x['HOURS_TO_NEXT_ICU']) if 'HOURS_TO_NEXT_ICU' in x else pd.Series(np.nan, index=x.index)
    verified = (cls >= 0) & ((cls != 4) | next_h.gt(720.).to_numpy())
    eligible = eligible.iloc[np.flatnonzero(verified)].copy()
    y = pd.Series(cls[verified], index=eligible.index, dtype='Int8')
    return make_table(eligible, y)


def load_atc3(path):
    d = pd.read_csv(path, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    need = {'STANDARD_NAME','ATC3_CODE','ATC3_NAME'}
    if not need.issubset(d):
        stop(f'{path}: missing {need-set(d.columns)}')
    if d.STANDARD_NAME.duplicated().any():
        stop('ATC3 mapping contains duplicate drug name')
    if not d.ATC3_CODE.str.fullmatch(r'[A-Z][0-9]{2}[A-Z]').all():
        stop('ATC3 mapping has blank/invalid ATC3_CODE')
    class_name = d.drop_duplicates('ATC3_CODE').set_index('ATC3_CODE').ATC3_NAME.to_dict()
    reviews = set(d.loc[d.get('NEEDS_REVIEW', pd.Series('',index=d.index)).str.upper().eq('YES'),'ATC3_CODE'])
    classes = sorted(set(d.ATC3_CODE)-EXCLUDE_MED)
    if not EXCLUDE_MED.issubset(set(d.ATC3_CODE)):
        stop('ATC3 mapping no longer includes all 8 previously excluded codes')
    return dict(zip(d.STANDARD_NAME, d.ATC3_CODE)), class_name, classes, reviews


def read_medication_source(base, db, c, name_to_atc, batch_size, diagnostics):
    """Collect precise after-48h positive pairs, mapped-Rx coverage, ambiguity.

    No exact future order for a class => 0 *only for covered stays*, and only
    when no same-class unknown-time order could overlap [48, exit).
    Earlier Rx without a new post-48h order never creates a positive.
    """
    f = Path(base)/'Label/prescription_events.parquet'
    if not f.is_file():
        raise FileNotFoundError(f)
    pf = parquet_file(f)
    schema = set(pf.schema_arrow.names)
    required = {'STAY','NAME','TIME_PRECISION'}
    if not required.issubset(schema):
        stop(f'{f}: missing {required-schema}')
    selected = sorted(required | (schema & {
        'DRUG_ORDER_HOURS', 'PRESCRIPTION_STARTTIME', 'PRESCRIPTION_START_DATE'}))
    # Every source stay is in this lookup; target labels are entered by SAMPLE_ID.
    eligible_index = set(c.index)
    stay_to_sid = c.SAMPLE_ID.to_dict()
    source_los = c.LOS_HOURS
    source_intime = c.INTIME
    precise_stays = set()
    post48 = defaultdict(set)       # ATC3 -> {SAMPLE_ID, ...}
    ambiguous = defaultdict(set)    # ATC3 -> {SAMPLE_ID, ...}
    unknown_name = set()            # sample IDs with unclassified Rx orders
    totals = {'database':db, 'eligible_gt72':len(c), 'rx_file':str(f),
              'rows_in_eligible_stays':0, 'mapped_rows':0, 'unmapped_rows':0,
              'precise_rows':0, 'future_rows':0,
              'out_of_icu_precise_rows':0, 'timing_ambiguous_rows':0}
    for frame in tqdm(parquet_batches(f, selected, batch_size),
                      desc=f'{db} prescription 48h-to-ICU-exit', unit='batch', leave=False):
        frame['STAY'] = norm_stay(frame.STAY)
        frame = frame[frame.STAY.isin(eligible_index)].copy()
        if frame.empty:
            continue
        totals['rows_in_eligible_stays'] += len(frame)
        frame['CLASS'] = frame.NAME.astype(str).map(name_to_atc)
        unmapped = frame.CLASS.isna()
        totals['unmapped_rows'] += int(unmapped.sum())
        # Unmapped prescription names make the absence of any class uncertain.
        unknown_name.update(frame.loc[unmapped,'STAY'].map(stay_to_sid).tolist())
        frame = frame[~unmapped].copy()
        if frame.empty:
            continue
        totals['mapped_rows'] += len(frame)
        prec = frame.TIME_PRECISION.astype('string').fillna('').str.lower().str.strip()
        offset = prec.str.contains('minute_offset', regex=False).fillna(False)
        timestamp = prec.eq('timestamp').fillna(False)
        dayonly = prec.isin(['day','date','date_only']).fillna(False)
        hours = pd.Series(np.nan, index=frame.index, dtype='float64')
        if 'DRUG_ORDER_HOURS' in frame:
            hours.loc[offset] = numeric(frame.loc[offset,'DRUG_ORDER_HOURS'])
        if 'PRESCRIPTION_STARTTIME' in frame and timestamp.any():
            ix = frame.index[timestamp]
            order_dt = pd.to_datetime(frame.loc[ix,'PRESCRIPTION_STARTTIME'], errors='coerce', utc=True)
            admission_dt = pd.to_datetime(source_intime.reindex(frame.loc[ix,'STAY']).to_numpy(),
                                          errors='coerce', utc=True)
            delta = (order_dt.to_numpy(dtype='datetime64[ns]') -
                     admission_dt.to_numpy(dtype='datetime64[ns]'))/np.timedelta64(1,'h')
            hours.loc[ix] = delta
        stay_los = pd.Series(source_los.reindex(frame.STAY).to_numpy(dtype='float64'),
                             index=frame.index)
        known_time = hours.notna() & np.isfinite(hours)
        valid = known_time & hours.ge(0.) & hours.lt(stay_los) & hours.lt(168.)
        # An order with a *known* time outside the ICU stay must not create
        # a positive or an ambiguous future order; it is simply out-of-ICU.
        totals['out_of_icu_precise_rows'] += int((known_time & ~valid).sum())
        future = valid & hours.ge(CUTOFF_H) & hours.lt(168.)
        totals['precise_rows'] += int(valid.sum())
        totals['future_rows'] += int(future.sum())
        for stay in frame.loc[valid,'STAY'].unique():
            precise_stays.add(stay_to_sid[stay])
        observed_pairs = frame.loc[future, ['STAY','CLASS']].drop_duplicates()
        for stay, cls in observed_pairs.itertuples(index=False, name=None):
            post48[cls].add(stay_to_sid[stay])
        uncertain = ~known_time
        totals['timing_ambiguous_rows'] += int(uncertain.sum())
        if uncertain.any():
            # Can a calendar-date-only order have happened after 48h but still
            # before ICU exit? If not, it does not affect this future label.
            ambiguous_rows = uncertain.copy()
            dates = frame.index[uncertain & dayonly]
            if len(dates) and 'PRESCRIPTION_START_DATE' in frame:
                raw_date = pd.to_datetime(frame.loc[dates,'PRESCRIPTION_START_DATE'],
                                          errors='coerce', utc=True).dt.normalize()
                anchor = pd.to_datetime(source_intime.reindex(frame.loc[dates,'STAY']).to_numpy(),
                                        errors='coerce', utc=True)
                start = (raw_date.to_numpy(dtype='datetime64[ns]') -
                         anchor.to_numpy(dtype='datetime64[ns]'))/np.timedelta64(1,'h')
                start = pd.Series(start, index=dates)
                possible = start.isna() | ((start+24 > CUTOFF_H) &
                                            (start < np.minimum(stay_los.reindex(dates), 168.)))
                ambiguous_rows.loc[dates] = possible
            # If time is missing or malformed, conservatively flag the class.
            for stay, cls in frame.loc[ambiguous_rows, ['STAY','CLASS']].drop_duplicates().itertuples(index=False, name=None):
                ambiguous[cls].add(stay_to_sid[stay])
    diagnostics.append({**totals, 'eligible_with_precise_mapped_rx':len(precise_stays),
                        'future_positive_pairs':sum(len(z) for z in post48.values()),
                        'ambiguous_pairs':sum(len(z) for z in ambiguous.values()),
                        'unmapped_stays':len(unknown_name)})
    return precise_stays, post48, ambiguous, unknown_name


def build_medication(root, sources, cohorts, name_to_atc, atc_names,
                     available_classes, reviewed_classes, batch_size,
                     require_both_splits=False):
    """Wide multi-label CSV (one stay, one row; each retained ATC3 a binary column)."""
    pools=[]
    positives=defaultdict(set)
    uncertainties=defaultdict(set)
    unknown_name_ids=set()
    timing_audit=[]
    for db in sources:
        c = cohorts[db]
        eligible = c[c.LOS_HOURS.gt(MED_MIN_LOS_H)].copy()
        if eligible.empty:
            continue
        coverage, observed, amb, unknown_names = read_medication_source(
            Path(root)/db, db, eligible, name_to_atc, batch_size, timing_audit)
        unknown_name_ids.update(unknown_names)
        covered = eligible[eligible.SAMPLE_ID.isin(coverage)].copy()
        if not covered.empty:
            pools.append(make_table(covered))
        for cl, sampleids in observed.items():
            positives[cl].update(sampleids)
        for cl, sampleids in amb.items():
            uncertainties[cl].update(sampleids)
    if not pools:
        stop('Medication: no usable source with >=1 precise mapped Rx per stay; cannot infer 0 labels')
    med = pd.concat(pools, ignore_index=True).sort_values('SAMPLE_ID').reset_index(drop=True)
    if med.SAMPLE_ID.duplicated().any():
        stop('Medication: duplicated SAMPLE_ID across source evidence pools')
    ids = med.SAMPLE_ID.to_numpy(dtype='int64')
    ids_set = set(ids)
    excluded=[]
    kept=[]
    stats=[]
    split_mask = {p: med.SPLIT.eq(p).to_numpy() for p in ['TRAIN','TEST']}
    for cls in available_classes:
        # 0 means no post-48h prescription recorded for this class in the
        # observed, coverage-qualified stay. 1 means >=1 precise future order.
        y = np.zeros(len(med), dtype='int8')
        positive_ids = positives[cls] & ids_set
        # Ambiguous future-timed orders or unmapped orders cannot justify 0.
        uncertain_ids = ((uncertainties[cls] | unknown_name_ids) & ids_set) - positive_ids
        if positive_ids:
            y[np.isin(ids, np.fromiter(positive_ids, dtype='int64'))] = 1
        if uncertain_ids:
            y[np.isin(ids, np.fromiter(uncertain_ids, dtype='int64'))] = -1
        npos = int((y == 1).sum())
        nneg = int((y == 0).sum())
        valid = npos + nneg
        counts = {}
        for split, mask in split_mask.items():
            yy = y[mask]
            counts[split] = (int((yy==1).sum()), int((yy==0).sum()), int((yy==-1).sum()))
        split_one_class = any(p == 0 or n == 0 for p,n,_ in counts.values())
        reason=''
        if not npos or not nneg:
            reason='ALL_ZERO_OR_ALL_ONE_IN_VALID_SAMPLES'
        elif require_both_splits and any(p == 0 or n == 0 for p,n,_ in counts.values()):
            reason='ALL_ZERO_OR_ALL_ONE_IN_TRAIN_OR_TEST'
        if reason:
            excluded.append(cls)
        else:
            kept.append(cls)
            values = pd.Series(y, dtype='Int8')
            med[cls] = values.mask(values.eq(-1), pd.NA)
        stats.append({'ATC3_CODE':cls,'ATC3_NAME':atc_names.get(cls,''),
                      'MAPPING_NEEDS_REVIEW':int(cls in reviewed_classes),
                      'STATUS':'EXCLUDED' if reason else 'KEPT',
                      'EXCLUSION_REASON':reason,
                      'SINGLE_CLASS_IN_TRAIN_OR_TEST':int(split_one_class),
                      'TOTAL_VALID':valid,'TOTAL_POS':npos,'TOTAL_NEG':nneg,
                      'TOTAL_UNKNOWN':int((y==-1).sum()),
                      'TOTAL_POS_PCT':round(100*npos/valid,4) if valid else None,
                      'TRAIN_POS':counts['TRAIN'][0], 'TRAIN_NEG':counts['TRAIN'][1],
                      'TRAIN_UNKNOWN':counts['TRAIN'][2],
                      'TRAIN_POS_PCT':round(100*counts['TRAIN'][0]/sum(counts['TRAIN'][:2]),4) if sum(counts['TRAIN'][:2]) else None,
                      'TEST_POS':counts['TEST'][0], 'TEST_NEG':counts['TEST'][1],
                      'TEST_UNKNOWN':counts['TEST'][2],
                      'TEST_POS_PCT':round(100*counts['TEST'][0]/sum(counts['TEST'][:2]),4) if sum(counts['TEST'][:2]) else None})
    med = med[['SAMPLE_ID','SPLIT','SOURCE_DB',*kept]]
    return med, pd.DataFrame(stats), pd.DataFrame(timing_audit), excluded, kept


def summarize_binary(task, wide, names, source_col=True):
    rows=[]
    for label in names:
        for group in ('TOTAL','TRAIN','TEST'):
            x = wide if group == 'TOTAL' else wide.loc[wide.SPLIT.eq(group)]
            z = numeric(x[label])
            valid = z.isin([0,1])
            pos = int(z.eq(1).sum())
            neg = int(z.eq(0).sum())
            rows.append(dict(TASK=task,LABEL=label,SPLIT=group,
                             SELECTED_SAMPLES=len(x),VALID_SAMPLES=int(valid.sum()),
                             POSITIVE=pos,NEGATIVE=neg,UNKNOWN=len(x)-int(valid.sum()),
                             POSITIVE_PCT=round(100*pos/int(valid.sum()),4) if valid.any() else None,
                             NEGATIVE_PCT=round(100*neg/int(valid.sum()),4) if valid.any() else None))
    return rows


def summarize_multiclass(task, frame, names):
    out=[]
    for group in ('TOTAL','TRAIN','TEST'):
        x = frame if group=='TOTAL' else frame.loc[frame.SPLIT.eq(group)]
        v = numeric(x.LABEL)
        valid=int(v.notna().sum())
        for i, name in enumerate(names):
            n=int(v.eq(i).sum())
            out.append(dict(TASK=task,LABEL=name,SPLIT=group,
                            SELECTED_SAMPLES=len(x),VALID_SAMPLES=valid,
                            CLASS_ID=i,CLASS_COUNT=n,
                            CLASS_PCT=round(100*n/valid,4) if valid else None))
    return out


def save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    frame.to_csv(temp, index=False, encoding='utf-8-sig')
    temp.replace(path)
    print(f'[Saved] {path} rows={len(frame):,}', flush=True)



# -----------------------------------------------------------------------------
# Stage2-native event targets (C1, C2, D1): never read Stage1 OBS/PROC here.
# -----------------------------------------------------------------------------
import csv
from collections import Counter

STAGE2_END_H = 168.0
K_TARGETS = 10
PROCEDURE_LABELS = (
    'Endotracheal Intubation',
    'Tracheostomy Creation',
    'Gastrostomy Tube Insertion',
    'Pleural Drainage With Device',
    'Nasal Enteral Tube Insertion',
)
# Source support determined in previous source-level procedure audit. This is
# combined with actual observed support in the Stage2 event stream and audited.
PROC_AUDITED_SOURCES = {
    'Endotracheal Intubation': {'MIMIC3','MIMIC4','NWICU'},
    'Tracheostomy Creation': {'MIMIC3','MIMIC4'},
    'Gastrostomy Tube Insertion': {'MIMIC3','MIMIC4'},
    'Pleural Drainage With Device': {'MIMIC3','MIMIC4'},
    'Nasal Enteral Tube Insertion': {'MIMIC4','NWICU'},
}


def load_stage2_dictionary(root):
    path=Path(root)/'event_types.csv'
    d=pd.read_csv(path,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    required={'EVENT_ID','TYPE','NAME','UNIT'}
    if not required.issubset(d):
        stop(f'{path}: missing {required-set(d)}')
    d['EVENT_ID']=pd.to_numeric(d.EVENT_ID,errors='raise').astype('int64')
    if d.EVENT_ID.duplicated().any():
        stop(f'{path}: duplicate EVENT_ID')
    d['TYPE']=d.TYPE.str.strip().str.upper()
    d['NAME']=d.NAME.str.strip()
    obs={int(r.EVENT_ID):(str(r.NAME),str(r.UNIT)) for r in d.loc[d.TYPE.eq('OBS')].itertuples(index=False)}
    procs={int(r.EVENT_ID):str(r.NAME) for r in d.loc[d.TYPE.eq('PROC')].itertuples(index=False)}
    cont=set(int(x) for x in d.loc[d.TYPE.eq('CONT'),'EVENT_ID'])
    missing=set(PROCEDURE_LABELS)-set(procs.values())
    if missing:
        stop(f'Stage2 compressed event_types.csv lacks selected Procedure labels: {sorted(missing)}')
    return obs,procs,cont


def choose_ten(groups, sid, seed, category):
    """Deterministic time/type-stratified sampling, no finite reservoir.

    Each group is keyed by (HOURS,EVENT_ID); conflicting values for exactly
    that key are excluded. Same-value duplicates are one target, so every copy
    is masked by the loader. This removes the previous 21-stay C2 failure.
    """
    candidates=sorted(((float(h),int(eid),float(v))
                      for (h,eid),v in groups.items() if v is not None),
                     key=lambda x:(x[0],x[1],x[2]))
    if len(candidates)<K_TARGETS:
        return []
    from collections import defaultdict as _dd
    import hashlib as _hash
    digest=_hash.blake2b(f'{seed}|{sid}|{category}'.encode('utf-8'),digest_size=8).digest()
    rng=np.random.default_rng(int.from_bytes(digest,'little'))
    bins=_dd(list)
    for row in candidates:
        h=row[0]
        if category=='C1':
            b=min(3,int(h//12.))
        else:
            b=0 if h<72. else (1 if h<120. else 2)
        bins[b].append(row)
    for b in bins:
        rng.shuffle(bins[b])
    chosen=[]
    types=set()
    while len(chosen)<K_TARGETS:
        advanced=False
        for b in sorted(bins):
            items=bins[b]
            if not items:
                continue
            index=next((j for j,item in enumerate(items) if item[1] not in types),0)
            target=items.pop(index)
            chosen.append(target)
            types.add(target[1])
            advanced=True
            if len(chosen)>=K_TARGETS:
                break
        if not advanced:
            stop(f'Internal sampler inconsistency: SAMPLE_ID={sid}')
    return chosen


def add_obs_groups(group, hours, event_ids, values, obs_ids):
    """Values for an identical time/type key must agree or be excluded."""
    valid=np.isfinite(values) & np.isin(event_ids,obs_ids)
    if not valid.any():
        return
    for h,e,v in zip(hours[valid],event_ids[valid],values[valid]):
        key=(float(h),int(e))
        if key in group:
            if group[key] is not None and group[key]!=float(v):
                group[key]=None
        else:
            group[key]=float(v)


class ObservationTargetWriter:
    cols=('SAMPLE_ID','SPLIT','SOURCE_DB','TARGET_INDEX','HOURS',
          'EVENT_ID','NAME','UNIT','TARGET_VALUE')
    def __init__(self,path):
        self.path=Path(path)
        self.f=self.path.open('w',encoding='utf-8-sig',newline='')
        self.writer=csv.writer(self.f)
        self.writer.writerow(self.cols)
        self.stays=Counter()
        self.targets=0
        self.type_counts=Counter()
        self.seen=set()
    def put(self,sid,split,db,selected,obs):
        if not selected:
            return
        if len(selected)!=K_TARGETS:
            stop(f'{sid}: expected exactly 10 observation targets')
        if sid in self.seen:
            stop(f'Duplicate observation targets for SAMPLE_ID {sid}')
        self.seen.add(sid)
        self.stays[split]+=1
        for i,(h,e,value) in enumerate(selected):
            name,unit=obs[e]
            self.writer.writerow([sid,split,db,i,format(h,'.17g'),e,
                                  name,unit,format(value,'.17g')])
            self.type_counts[(name,split)]+=1
            self.targets+=1
    def close(self):
        if not self.f.closed:
            self.f.close()
    def summary(self):
        return {'stays':len(self.seen),'train':self.stays['TRAIN'],
                'test':self.stays['TEST'],'targets':self.targets}


def event_shards(input_root):
    root=Path(input_root)
    files=sorted((root/'events').glob('part-*.parquet'))
    if not files:
        stop(f'No Stage2 compressed event shards under {root/"events"}')
    return files


def scan_stage2_events(input_root,reg,cohort_full,output,batch_size,seed):
    """ONE read of all Stage2 INPUT event shards constructs C1/C2/D1 evidence.

    Registry SAMPLE_ID is unique; each ID must occur in at most one compressed
    shard. Rows in each shard are sorted by SAMPLE_ID, including across batches.
    """
    obs,procs,cont=load_stage2_dictionary(input_root)
    obs_ids=np.fromiter(obs.keys(),dtype='int64')
    proc_ids=np.fromiter(procs.keys(),dtype='int64')
    known=set(int(sid) for sid in reg.SAMPLE_ID)
    meta={}
    for db,c in cohort_full.items():
        for r in c.itertuples(index=False):
            meta[int(r.SAMPLE_ID)]=(db,str(r.SPLIT),float(r.LOS_HOURS))
    if set(meta)!=known:
        stop(f'Cohort join incomplete: {len(meta)} metadata stays versus {len(known)} registry')

    target_c1=ObservationTargetWriter(output/'observation_imputation.csv')
    target_c2=ObservationTargetWriter(output/'observation_forecasting.csv')
    nonempty=set()
    proc_stays=set()  # stay-level evidence for a PROC-recording source
    proc_future_mask={}  # bit set when selected future procedure observed
    proc_class_source=defaultdict(set)
    diag=Counter()
    processed_ids=set()
    current_sid=None
    group_c1={}
    group_c2={}
    has_input=False
    has_proc=False
    future_bits=0

    def finish():
        nonlocal current_sid,group_c1,group_c2,has_input,has_proc,future_bits
        if current_sid is None:
            return
        if current_sid in processed_ids:
            stop(f'Stage2 Input SAMPLE_ID repeated: {current_sid}')
        processed_ids.add(current_sid)
        if has_input:
            nonempty.add(current_sid)
            db,split,los=meta[current_sid]
            if los>48:
                c1=choose_ten(group_c1,current_sid,seed,'C1')
                c2=choose_ten(group_c2,current_sid,seed,'C2')
                target_c1.put(current_sid,split,db,c1,obs)
                target_c2.put(current_sid,split,db,c2,obs)
                if not c1: diag['C1_stays_fewer_than_10']+=1
                if not c2: diag['C2_stays_fewer_than_10']+=1
            if los>72 and has_proc:
                proc_stays.add(current_sid)
                proc_future_mask[current_sid]=future_bits
        current_sid=None
        group_c1={}
        group_c2={}
        has_input=False
        has_proc=False
        future_bits=0

    try:
        for path in tqdm(event_shards(input_root),desc='Stage2 OBS+PROC [0,168h)',unit='shard'):
            finish()   # SAMPLE_ID cannot cross shard boundaries
            last_seen_sid=None
            for frame in parquet_batches(path,['SAMPLE_ID','HOURS','EVENT_ID','VALUE'],batch_size):
                sid=frame.SAMPLE_ID.to_numpy(dtype='int64')
                if not len(sid):
                    continue
                if np.any(sid[1:]<sid[:-1]) or (last_seen_sid is not None and sid[0]<last_seen_sid):
                    stop(f'{path}: shard not ordered by SAMPLE_ID')
                last_seen_sid=int(sid[-1])
                hours=numeric(frame.HOURS).to_numpy(dtype='float64')
                eid=numeric(frame.EVENT_ID).to_numpy(dtype='int64')
                val=numeric(frame.VALUE).to_numpy(dtype='float64')
                if not np.isfinite(hours).all() or not ((hours>=0.)&(hours<168.)).all():
                    stop(f'{path}: INPUT contains invalid/extra-window time; expected 0<=HOURS<168')
                starts=np.r_[0,np.flatnonzero(sid[1:]!=sid[:-1])+1]
                ends=np.r_[starts[1:],len(sid)]
                for a,b in zip(starts,ends):
                    si=int(sid[a])
                    if current_sid!=si:
                        finish()
                        if si not in meta:
                            stop(f'Unknown SAMPLE_ID {si} in Stage2 INPUT')
                        current_sid=si
                    db,split,los=meta[si]
                    h=hours[a:b]; e=eid[a:b]; v=val[a:b]
                    first=(h<48.)
                    if first.any():
                        readable=first.copy()
                        if cont:
                            is_cont=np.isin(e,list(cont))
                            readable&=~(is_cont & (~np.isfinite(v) | (h+v>48.)))
                        if readable.any():
                            has_input=True
                    if los>48:
                        m1=first & np.isin(e,obs_ids) & np.isfinite(v)
                        if m1.any():
                            add_obs_groups(group_c1,h[m1],e[m1],v[m1],obs_ids)
                        m2=(h>=48.)&(h<min(168.,los))&np.isin(e,obs_ids)&np.isfinite(v)
                        if m2.any():
                            add_obs_groups(group_c2,h[m2],e[m2],v[m2],obs_ids)
                    if los>72:
                        pm=(h<min(168.,los)) & np.isin(e,proc_ids)
                        if pm.any():
                            has_proc=True
                            pe=e[pm]
                            ph=h[pm]
                            for pi in np.unique(pe):
                                name=procs[int(pi)]
                                proc_class_source[db].add(name)
                                if name in PROCEDURE_LABELS and np.any(ph[pe==pi]>=48.):
                                    future_bits|=(1<<PROCEDURE_LABELS.index(name))
                    diag['event_rows_scanned']+=b-a
            finish()
        finish()
    finally:
        target_c1.close()
        target_c2.close()

    if not nonempty:
        stop('No nonempty [0,48h) samples in Stage2 INPUT')
    return {
        'nonempty':nonempty,'procedures_with_stream':proc_stays,
        'procedure_future_bits':proc_future_mask,'procedure_source_support':proc_class_source,
        'observation_dictionary':obs,
        'c1':target_c1,'c2':target_c2,'diagnostics':dict(diag),
    }


def stage2_procedure_labels(cohorts,scan,min_test_positive=50):
    """Multi-label procedure occurrence in [48,min(168,ICU exit))."""
    observed=scan['procedures_with_stream']
    future=scan['procedure_future_bits']
    src=scan['procedure_source_support']
    pool=[]
    stats=[]
    for db,c in cohorts.items():
        e=c[c.LOS_HOURS.gt(72.) & c.SAMPLE_ID.isin(observed)]
        if e.empty:
            continue
        for r in e.itertuples(index=False):
            record={'SAMPLE_ID':int(r.SAMPLE_ID),'SPLIT':r.SPLIT,'SOURCE_DB':db}
            bits=future.get(int(r.SAMPLE_ID),0)
            for j,name in enumerate(PROCEDURE_LABELS):
                # A source must document the class in Stage2 and have passed
                # earlier source-level coverage audit. No PROC stream -> no 0.
                supported=(db in PROC_AUDITED_SOURCES[name] and name in src[db])
                record[name]=int(bool(bits&(1<<j))) if supported else pd.NA
            if any(pd.notna(record[n]) for n in PROCEDURE_LABELS):
                pool.append(record)
    if not pool:
        stop('No eligible D1 rows with procedure-stream evidence')
    full=pd.DataFrame(pool).sort_values('SAMPLE_ID').reset_index(drop=True)
    if full.SAMPLE_ID.duplicated().any():
        stop('D1 duplicated SAMPLE_ID')
    kept=[]
    for name in PROCEDURE_LABELS:
        y=full[name]
        p=int(y.eq(1).sum());n=int(y.eq(0).sum())
        tp=int(y.loc[full.SPLIT.eq('TEST')].eq(1).sum())
        tr=int(y.loc[full.SPLIT.eq('TRAIN')].eq(1).sum())
        if p==0 or n==0:
            reason='ALL_ZERO_OR_ALL_ONE'
        elif tp<min_test_positive:
            reason=f'TEST_POS_LT_{min_test_positive}'
        else:
            reason=''
            kept.append(name)
        entry={'PROCEDURE_LABEL':name,'STATUS':'KEPT' if not reason else 'EXCLUDED',
               'EXCLUSION_REASON':reason,'TOTAL_POS':p,'TOTAL_NEG_CANDIDATE':n,
               'TOTAL_UNKNOWN':int(y.isna().sum()),'TRAIN_POS':tr,'TEST_POS':tp,
               'SOURCE_SUPPORT':'|'.join(db for db in DBS if db in PROC_AUDITED_SOURCES[name] and name in src[db])}
        for sp in ('TRAIN','TEST'):
            yy=y.loc[full.SPLIT.eq(sp)]
            pp=int(yy.eq(1).sum());nn=int(yy.eq(0).sum());total=pp+nn
            entry[f'{sp}_VALID']=total
            entry[f'{sp}_NEG_CANDIDATE']=nn
            entry[f'{sp}_POS_PCT']=round(100*pp/total,4) if total else None
        stats.append(entry)
    res=full[['SAMPLE_ID','SPLIT','SOURCE_DB',*kept]].copy()
    return res,pd.DataFrame(stats),kept


def observation_type_audit(scan):
    names=sorted({x[0] for x in scan['c1'].type_counts}|{x[0] for x in scan['c2'].type_counts})
    rows=[]
    for name in names:
        for kind in ('c1','c2'):
            c=scan[kind].type_counts
            tr=int(c[(name,'TRAIN')]);te=int(c[(name,'TEST')])
            if tr+te:
                rows.append({'TASK':kind.upper(),'OBSERVATION_NAME':name,
                             'TOTAL_TARGETS':tr+te,'TRAIN_TARGETS':tr,'TEST_TARGETS':te})
    return pd.DataFrame(rows)


def run_self_test():
    # In-memory corner cases; does not touch real data or label output.
    group={}
    add_obs_groups(group,np.array([50.,50.,60.,66.]),np.array([1,1,2,3]),
                   np.array([5.,7.,8.,9.]),np.array([1,2,3]))
    assert group[(50.,1)] is None and group[(60.,2)]==8.
    many={(50.+i/4.,i):float(i) for i in range(20)}
    s1=choose_ten(many,456,42,'C2')
    s2=choose_ten(many,456,42,'C2')
    assert s1==s2 and len(s1)==10 and len({(h,e) for h,e,v in s1})==10
    assert choose_ten({(0.,1):2.},1,42,'C1')==[]
    print('SELF-TEST PASS: duplicate conflicts, deterministic exact 10, <10 exclusion')


def main():
    p=argparse.ArgumentParser(description='Rebuild ALL eight HarmoICU Stage2 labels: Stage1 outcomes/Rx, Stage2 0-168h OBS/PROC')
    p.add_argument('--stage1-root',type=Path,default=Path('Stage1data'))
    p.add_argument('--registry',type=Path,default=Path('Stage2data/train_test.csv'))
    p.add_argument('--input-root',type=Path,default=Path('Stage2data/INPUT'))
    p.add_argument('--mapping',type=Path,default=Path('mapping/Mapping_medication_ATC3.csv'))
    p.add_argument('--out',type=Path,default=Path('Stage2data/LABEL'))
    p.add_argument('--batch-size',type=int,default=100_000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--med-sources',nargs='+',default=list(DEFAULT_RX_SOURCES))
    p.add_argument('--require-both-splits-balanced',action='store_true')
    p.add_argument('--procedure-min-test-positive',type=int,default=50)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.batch_size<1000 or args.seed<0 or args.procedure_min_test_positive<0:
        p.error('batch-size >= 1000, seed >= 0, procedure-min-test-positive >= 0 required')
    for path in (args.stage1_root,args.registry,args.input_root,args.mapping):
        if not path.exists():
            p.error(f'Missing required input: {path}')
    if any(db not in DBS for db in args.med_sources):
        p.error('Unknown medication source DB')
    name_to_atc,atc_names,med_classes,reviews=load_atc3(args.mapping)
    reg=load_registry(args.registry)
    # Load cohort metadata, mapping and Stage1 split once. Nonempty is determined
    # solely from compressed Stage2 events below, not an existing LABEL cache.
    all_ids=set(int(x) for x in reg.SAMPLE_ID)
    cohort_full={}
    for db in tqdm(DBS,desc='Cohort metadata / Stage1 split',unit='db'):
        cohort_full[db]=cohort_by_source(args.stage1_root,reg,db,all_ids)
    print(f'[Registry] {len(reg):,} stays; scan compressed Stage2 0-168h once',flush=True)
    # Build into a fresh staging directory; no pre-existing label file required.
    staging=args.out.parent/f'.{args.out.name}_new_build'
    if staging.exists():
        stop(f'Unfinished staging directory exists: {staging}. Inspect/remove it before rerunning.')
    staging.mkdir(parents=True,exist_ok=False)
    try:
        scan=scan_stage2_events(args.input_root,reg,cohort_full,staging,args.batch_size,args.seed)
        nonempty=scan['nonempty']
        print(f'[Stage2] nonempty first48={len(nonempty):,}; '
              f'C1={scan["c1"].summary()}, C2={scan["c2"].summary()}',flush=True)
        cohorts={db:c.loc[c.SAMPLE_ID.isin(nonempty)].copy() for db,c in cohort_full.items()}
        task_list={'mortality':[],'los_6class':[],'phenotyping':[],'icu_readmission_5class':[]}
        phenotype_names=None
        for db in tqdm(DBS,desc='Four fixed Stage1 outcomes',unit='db'):
            c=cohorts[db]
            base=args.stage1_root/db
            task_list['mortality'].append(make_mortality(base,c))
            task_list['los_6class'].append(make_los(base,db,c,args.batch_size))
            ph,names=make_phenotyping(base,c)
            if phenotype_names is None:
                phenotype_names=names
            elif phenotype_names!=names:
                stop(f'{db}: Phenotyping label names inconsistent')
            task_list['phenotyping'].append(ph)
            task_list['icu_readmission_5class'].append(make_readmission(base,c))
        frames={k:pd.concat(v,ignore_index=True).sort_values('SAMPLE_ID').reset_index(drop=True)
                for k,v in task_list.items()}
        for k,v in frames.items():
            if v.SAMPLE_ID.duplicated().any():
                stop(f'{k}: duplicate SAMPLE_ID')
        med,med_audit,med_source,med_excluded,med_kept=build_medication(
            args.stage1_root,args.med_sources,cohorts,
            name_to_atc,atc_names,med_classes,reviews,args.batch_size,
            require_both_splits=args.require_both_splits_balanced)
        proc,proc_audit,proc_kept=stage2_procedure_labels(
            cohorts,scan,args.procedure_min_test_positive)
        for key,frame in frames.items():
            save_csv(frame,staging/(key+'.csv'))
        save_csv(med,staging/'medication_after48.csv')
        save_csv(proc,staging/'procedure_after48.csv')
        save_csv(med_audit,staging/'medication_class_audit.csv')
        save_csv(med_source,staging/'medication_source_audit.csv')
        save_csv(proc_audit,staging/'procedure_class_audit.csv')
        save_csv(observation_type_audit(scan),staging/'observation_target_type_audit.csv')
        distribution=[]
        distribution+=summarize_binary('Mortality',frames['mortality'],['LABEL'])
        distribution+=summarize_multiclass('LOS',frames['los_6class'],LOS_NAMES)
        distribution+=summarize_binary('Phenotyping',frames['phenotyping'],phenotype_names)
        distribution+=summarize_multiclass('ICU_Readmission',frames['icu_readmission_5class'],READM_NAMES)
        distribution+=summarize_binary('Medication',med,med_kept)
        distribution+=summarize_binary('Procedure',proc,proc_kept)
        save_csv(pd.DataFrame(distribution),staging/'label_distribution.csv')
        report={
            'definition':'Eight task groups, Stage2 INPUT 0<=HOURS<168 complete event horizon',
            'model_context':'All tasks may read [0,48h) only; imputation targets must be masked from this context',
            'registered_stays':len(reg),'nonempty_pre48_stays':len(nonempty),
            'source_registry':'Stage2data/train_test.csv original stay-level TRAIN/TEST retained',
            'fixed_task_stays':{k:{'total':len(v),'train':int(v.SPLIT.eq('TRAIN').sum()),
                                      'test':int(v.SPLIT.eq('TEST').sum())} for k,v in frames.items()},
            'C1_imputation':scan['c1'].summary(),
            'C2_forecasting':scan['c2'].summary(),
            'C1_rule':'LOS>48h, >=10 distinct valid OBS groups in [0,48), select exactly 10; MASK every matching value',
            'C2_rule':'LOS>48h, >=10 valid OBS groups in [48,min(168,ICU exit)), select exactly 10',
            'D1_procedure':{'stays':len(proc),'class_count':len(proc_kept),'classes':proc_kept,
                            'min_TEST_positives':args.procedure_min_test_positive,
                            'negative_coverage_assumption':'Stay has at least one Stage2 procedure record; source class was documented in audit; zero is candidate'},
            'D2_medication':{'stays':len(med),'class_count':len(med_kept),'classes':med_kept,
                             'excluded_legacy':sorted(EXCLUDE_MED),'excluded_constant':med_excluded,
                             'source_policy':list(args.med_sources),
                             'window':'48<=ORDER_HOURS<min(168,ICU LOS hours)',
                             'label_semantics':'new prescription order (NOT Stage2 MED administration)',
                             'negative_coverage_assumption':'at least one precise mapped Rx and selected source coverage; zero is candidate'},
            'Stage1_usage':'Only outcomes/cohort metadata, split crosscheck, and prescription_events.parquet. Never Stage1 observations/procedure.',
            'safety_notes':['Negative D1/D2 is conditional on source capture; no observation of a class is not proven clinical no-treatment.',
                            'No >168h event is included in any event-based target.',
                            'Same-patient multiple stays can still cross TRAIN/TEST (stay-level split).',
                            'Some ATC3 mappings marked NEEDS_REVIEW still require clinical confirmation.',
                            'C2 input must exclude all events at time >=48h.'],
            'event_scan_diagnostics':scan['diagnostics'],
        }
        (staging/'label_build_report.json').write_text(
            json.dumps(report,ensure_ascii=False,indent=2,default=json_numpy_default),encoding='utf-8')
        # Commit generated files. We do not delete any other user file.
        args.out.mkdir(parents=True,exist_ok=True)
        for file in sorted(staging.iterdir()):
            if file.is_file():
                file.replace(args.out/file.name)
        staging.rmdir()
        print('\n=== GENERATED ALL 8 LABEL GROUPS ===',flush=True)
        for k,v in report['fixed_task_stays'].items():
            print(f'{k}: total={v["total"]:,} train={v["train"]:,} test={v["test"]:,}')
        print('C1:',report['C1_imputation'])
        print('C2:',report['C2_forecasting'])
        print('D1 Procedure:',len(proc),'stays,',len(proc_kept),'classes')
        print('D2 Medication:',len(med),'stays,',len(med_kept),'classes')
        print('Output:',args.out.resolve())
    except Exception:
        print(f'[ERROR] Build failed before completion. Temporary files retained under {staging}',
              file=sys.stderr,flush=True)
        raise

if __name__=='__main__':
    main()
