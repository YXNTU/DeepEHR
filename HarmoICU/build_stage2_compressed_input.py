#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU Stage2 Step1 v5: compressed, sample-addressable unified INPUT.

Input : Stage1data/<DB>/Input/{static.csv, observations.parquet,
         medications.parquet,procedure_events.parquet,procedure_continuous.parquet}
         Stage1data/<DB>/Split/train_test.csv
         mapping/Medication_Unit_Selection.csv
Output: Stage2data/INPUT/{static.parquet,event_types.csv,events/part-*.parquet,manifest.json}
        Stage2data/train_test.csv and Stage2data/build_report.json

No TXT; no task Labels; no extra medication selection scan.
Completely compressed disk-based sharding: primary ZSTD Parquet -> secondary
ZSTD Parquet -> sorted final ZSTD Parquet. Scratch buckets deleted as processed.
Event data stored numerically as SAMPLE_ID, HOURS, EVENT_ID, VALUE;
event_types.csv reconstructs TYPE, NAME, UNIT. One patient stay remains a logical sample.

WARNING: CONT duration is recorded at treatment START, and must be hidden from
prediction at CUTOFF when START + DURATION > CUTOFF (see read script).
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

DBS = ("MIMIC3", "MIMIC4", "EHRSHOT", "eICU", "HIRID", "INSPIRE", "NWICU", "SICDB")
STATIC_FIELDS = ("AGE", "GENDER", "RACE_ETHNICITY", "ADMISSION_TYPE", "ICU_TYPE", "PRIOR_ICU_STAYS")
LIMIT_H = 168.0
EVENT_COLS = ["SAMPLE_ID", "HOURS", "EVENT_ID", "VALUE"]
NA_STRINGS = {"", "NAN", "NAT", "NONE", "NULL", "<NA>", "UNKNOWN", "N/A"}
SOURCE_INPUTS = (
    ("OBS", "observations.parquet", ["STAY", "HOURS", "NAME", "VALUE", "STANDARD_UNIT"]),
    ("MED", "medications.parquet", ["STAY", "HOURS", "NAME", "VALUE", "UNIT", "QUANTITY_TYPE"]),
    ("PROC", "procedure_events.parquet", ["STAY", "HOURS", "NAME"]),
    ("CONT", "procedure_continuous.parquet", ["STAY", "HOURS", "NAME", "END_HOURS", "DURATION_HOURS"]),
)

ADMISSION_MAP = {
    "EMERGENCY": "ACUITY_EMERGENCY", "EW EMER.": "ACUITY_EMERGENCY",
    "DIRECT EMER.": "ACUITY_EMERGENCY", "URGENT": "ACUITY_URGENT",
    "ELECTIVE": "ACUITY_ELECTIVE", "ELECTIVE-ROUTINE": "ACUITY_ELECTIVE",
    "EMERGENCY DEPARTMENT": "ORIGIN_ED", "FLOOR": "ORIGIN_FLOOR",
    "ACUTE CARE/FLOOR": "ORIGIN_FLOOR", "OPERATING ROOM": "ORIGIN_OPERATING_ROOM",
    "RECOVERY ROOM": "ORIGIN_RECOVERY", "PACU": "ORIGIN_RECOVERY",
    "DIRECT ADMIT": "ORIGIN_DIRECT_ADMIT", "ICU": "ORIGIN_ICU",
    "OTHER ICU": "ORIGIN_ICU", "OTHER HOSPITAL": "ORIGIN_OTHER_HOSPITAL",
    "STEP-DOWN UNIT (SDU)": "ORIGIN_STEP_DOWN",
    "OBSERVATION": "ORIGIN_OBSERVATION",
    "CHEST PAIN CENTER": "ORIGIN_CHEST_PAIN_CENTER",
    "OBSERVATION ADMIT": "ENCOUNTER_OBSERVATION",
    "EU OBSERVATION": "ENCOUNTER_OBSERVATION",
    "DIRECT OBSERVATION": "ENCOUNTER_OBSERVATION",
    "AMBULATORY OBSERVATION": "ENCOUNTER_OBSERVATION",
}
ICU_MAP = {
    "MICU": "MEDICAL", "MEDICAL INTENSIVE CARE UNIT (MICU)": "MEDICAL",
    "SICU": "SURGICAL", "SURGICAL INTENSIVE CARE UNIT (SICU)": "SURGICAL",
    "TRAUMA SICU (TSICU)": "SURGICAL", "TSICU": "SURGICAL",
    "MED-SURG ICU": "MEDICAL_SURGICAL",
    "MEDICAL/SURGICAL INTENSIVE CARE UNIT (MICU/SICU)": "MEDICAL_SURGICAL",
    "CCU-CTICU": "CARDIAC", "CARDIAC VASCULAR INTENSIVE CARE UNIT (CVICU)": "CARDIAC",
    "CARDIAC ICU": "CARDIAC", "CORONARY CARE UNIT (CCU)": "CARDIAC",
    "CSICU": "CARDIAC", "CSRU": "CARDIAC", "CCU": "CARDIAC",
    "CTICU": "CARDIAC", "CICU": "CARDIAC",
    "NEURO ICU": "NEURO", "NSICU": "NEURO",
    "NEURO SURGICAL INTENSIVE CARE UNIT (NEURO SICU)": "NEURO",
    "ICU": "GENERAL_ICU", "INTENSIVE CARE": "GENERAL_ICU",
    "INTENSIVE CARE UNIT (ICU)": "GENERAL_ICU",
}

def textval(x, unknown="") -> str:
    if x is None:
        return unknown
    try:
        if pd.isna(x):
            return unknown
    except (TypeError, ValueError):
        pass
    s = str(x).strip()
    return unknown if s.upper() in NA_STRINGS else s

def format_num(x):
    try:
        y = float(x)
    except (TypeError, ValueError, OverflowError):
        return ""
    return format(y, ".15g") if math.isfinite(y) else ""

def canonical_unit(x):
    return "".join(textval(x).lower().replace("μ", "µ").split())

def clean_text(series):
    return (series.astype("string").fillna("")
            .str.replace("\t", " ", regex=False)
            .str.replace("\r", " ", regex=False)
            .str.replace("\n", " ", regex=False).str.strip())

def static_fields(r, db):
    age = format_num(r.get("AGE"))
    gender = textval(r.get("GENDER")).upper()
    race = textval(r.get("RACE_ETHNICITY")).upper()
    adm = textval(r.get("ADMISSION_TYPE")).upper()
    if adm.startswith("HOSPITAL ENCOUNTER"):
        parts = [x.strip() for x in adm.split("|")]
        facet = parts[2] if len(parts) >= 3 else ""
        if facet in {"EMERGENCY", "EMERGENT", "EMERGENT/EMTALA"}:
            adm = "ACUITY_EMERGENCY"
        elif facet == "URGENT":
            adm = "ACUITY_URGENT"
        elif facet == "ELECTIVE":
            adm = "ACUITY_ELECTIVE"
        elif facet == "TRAUMA CENTER":
            adm = "ORIGIN_TRAUMA_CENTER"
        else:
            adm = "UNKNOWN"
    else:
        adm = ADMISSION_MAP.get(adm, "UNKNOWN")
    icu = textval(r.get("ICU_TYPE")).upper()
    prior = format_num(r.get("PRIOR_ICU_STAYS"))
    return {
        "AGE": float(age) if age and 0 < float(age) < 150 else np.nan,
        "GENDER": gender if gender in ("MALE", "FEMALE") else "UNKNOWN",
        "RACE_ETHNICITY": race if race in {"WHITE", "BLACK", "ASIAN", "HISPANIC_LATINO", "OTHER"} else "UNKNOWN",
        "ADMISSION_TYPE": adm,
        "ICU_TYPE": "UNKNOWN" if db == "SICDB" else ICU_MAP.get(icu, "UNKNOWN"),
        "PRIOR_ICU_STAYS": int(float(prior)) if prior and float(prior) >= 0 and float(prior).is_integer() else None,
    }

def build_registry(root, dbs, max_stays, nparts):
    rows, statics, maps = [], [], {}
    for db in tqdm(dbs, desc="[1/3] Registry / Static", unit="db"):
        sfile = root / db / "Input" / "static.csv"
        pfile = root / db / "Split" / "train_test.csv"
        if not sfile.is_file() or not pfile.is_file():
            raise FileNotFoundError(f"Missing {sfile} or {pfile}")
        st = pd.read_csv(sfile, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        sp = pd.read_csv(pfile, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if not {"STAY", *STATIC_FIELDS}.issubset(st.columns) or not {"STAY", "PARTITION"}.issubset(sp.columns):
            raise ValueError(f"Invalid Static/Split schema in {db}")
        if st.STAY.duplicated().any() or sp.STAY.duplicated().any():
            raise ValueError(f"Duplicate Stay in {db}")
        if set(st.STAY) != set(sp.STAY):
            raise ValueError(f"Static/Split Stay mismatch in {db}")
        if not sp.PARTITION.str.lower().isin(["train", "test"]).all():
            raise ValueError(f"Unknown split in {db}")
        cols = [c for c in ("STAY", "SUBJECT_ID", "PARTITION") if c in sp]
        st = st.merge(sp[cols], how="left", on="STAY", validate="one_to_one", suffixes=("", "_SPLIT"))
        st.sort_values("STAY", kind="mergesort", inplace=True)
        if max_stays > 0:
            st = st.head(max(0, max_stays - len(rows)))
        local = {}
        for r in st.to_dict("records"):
            sid = len(rows) + 1
            stay = str(r["STAY"])
            split = str(r["PARTITION"]).lower()
            subj = r.get("SUBJECT_ID_SPLIT", r.get("SUBJECT_ID", ""))
            shard_id = ((sid-1) % nparts)
            rows.append({"SAMPLE_ID": sid, "SOURCE_DB": db, "SOURCE_STAY": stay,
                         "SOURCE_SUBJECT_ID": textval(subj), "PARTITION": split,
                         "EVENT_SHARD": f"INPUT/events/part-{shard_id:04d}.parquet"})
            statics.append({"SAMPLE_ID": sid, **static_fields(r, db)})
            local[stay] = sid
        maps[db] = local
    if not rows:
        raise ValueError("No Stay to export")
    return rows, statics, maps

def load_medication_policy(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing fixed medication policy {path}")
    tab = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    req = {"NAME", "SELECTED_QUANTITY_TYPE", "SELECTED_UNIT", "EXPORT_STATUS"}
    if not req.issubset(tab.columns) or tab.empty or tab.NAME.duplicated().any():
        raise ValueError("Medication policy file invalid")
    chosen = {}
    for r in tab.to_dict("records"):
        if r["EXPORT_STATUS"] == "KEPT_NUMERIC_BRANCH":
            k = (str(r["SELECTED_QUANTITY_TYPE"]).strip().upper(), canonical_unit(r["SELECTED_UNIT"]))
            if not all(k):
                raise ValueError(f"Invalid numeric policy for {r['NAME']}")
            chosen[r["NAME"]] = k
        elif r["EXPORT_STATUS"] != "DROP_ALL_NO_NUMERIC":
            raise ValueError(f"Unknown medication policy status: {r['EXPORT_STATUS']}")
    return chosen, {"file": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "drug_names": len(tab), "selected_numeric_names": len(chosen)}

def iter_stage1_batches(path, columns, batch_size, limit, keep_stays=None):
    import pyarrow as pa
    import pyarrow.dataset as ds
    if not path.exists():
        raise FileNotFoundError(path)
    dataset = ds.dataset(str(path), format="parquet")
    missing = set(columns) - set(dataset.schema.names)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    time_type = dataset.schema.field("HOURS").type
    filt = None
    if pa.types.is_floating(time_type) or pa.types.is_integer(time_type):
        filt = (ds.field("HOURS") >= 0) & (ds.field("HOURS") < limit)
    if keep_stays is not None and 0 < len(keep_stays) <= 5000:
        stay_type = dataset.schema.field("STAY").type
        if pa.types.is_integer(stay_type):
            try:
                vals = [int(x) for x in keep_stays]
            except ValueError:
                vals = None
        elif pa.types.is_string(stay_type) or pa.types.is_large_string(stay_type):
            vals = list(keep_stays)
        else:
            vals = None
        if vals is not None:
            stay_filt = ds.field("STAY").isin(vals)
            filt = stay_filt if filt is None else (filt & stay_filt)
    scan = dataset.scanner(columns=columns, batch_size=batch_size, filter=filt, use_threads=True)
    for batch in scan.to_batches():
        df = batch.to_pandas()
        hours = pd.to_numeric(df["HOURS"], errors="coerce")
        df = df.loc[hours.ge(0) & hours.lt(limit)].copy()
        if len(df):
            yield df

def convert_events(frame, staymap, kind, med_policy, obs_units, counters):
    sid = frame.STAY.astype("string").map(staymap)
    hour = pd.to_numeric(frame.HOURS, errors="coerce")
    good = sid.notna() & hour.ge(0) & hour.lt(LIMIT_H) & np.isfinite(hour)
    counters[f"{kind}_unlinked_or_invalid"] += int((~good).sum())
    if not good.any():
        return None
    d = frame.loc[good].copy()
    idv = sid.loc[d.index].to_numpy(dtype=np.int32, copy=True)
    hh = hour.loc[d.index].to_numpy(dtype=np.float64, copy=True)
    names = clean_text(d.NAME)
    good_name = names.ne("").to_numpy(dtype=bool)
    counters[f"{kind}_missing_name"] += int((~good_name).sum())
    d = d.iloc[np.flatnonzero(good_name)].copy()
    if d.empty:
        return None
    idv, hh = idv[good_name], hh[good_name]
    names = names.iloc[np.flatnonzero(good_name)].reset_index(drop=True)
    vals = np.full(len(d), np.nan, dtype=np.float64)
    units = pd.Series([""]*len(d), dtype="string")
    keep = np.ones(len(d), dtype=bool)
    if kind == "OBS":
        raw_val = pd.to_numeric(d.VALUE, errors="coerce").to_numpy(dtype=np.float64)
        keep = np.isfinite(raw_val)
        counters["OBS_invalid_numeric"] += int((~keep).sum())
        vals = raw_val
        units = clean_text(d.STANDARD_UNIT).str.lower().str.replace(r"\s+", "", regex=True).reset_index(drop=True)
        pairs = pd.DataFrame({"NAME": names, "UNIT": units}).iloc[np.flatnonzero(keep)].drop_duplicates()
        for n, u in pairs.itertuples(index=False, name=None):
            seen = obs_units.setdefault(str(n), str(u))
            if seen != str(u):
                raise RuntimeError(f"OBS inconsistent UNIT for {n!r}: {seen!r} vs {u!r}")
    elif kind == "MED":
        raw_val = pd.to_numeric(d.VALUE, errors="coerce").to_numpy(dtype=np.float64)
        units = clean_text(d.UNIT).str.lower().str.replace(r"\s+", "", regex=True).reset_index(drop=True)
        qty = clean_text(d.QUANTITY_TYPE).str.upper().reset_index(drop=True)
        selected = names.map(med_policy)
        keep = np.fromiter((np.isfinite(v) and isinstance(ch, tuple) and q == ch[0] and u == ch[1]
                            for v, ch, q, u in zip(raw_val, selected, qty, units)),
                           dtype=bool, count=len(d))
        counters["MED_name_only_dropped"] += int((~np.isfinite(raw_val)).sum())
        counters["MED_minority_numeric_dropped"] += int((np.isfinite(raw_val) & ~keep).sum())
        vals = raw_val
    elif kind == "PROC":
        pass
    elif kind == "CONT":
        end = pd.to_numeric(d.END_HOURS, errors="coerce").to_numpy(dtype=np.float64)
        dur = pd.to_numeric(d.DURATION_HOURS, errors="coerce").to_numpy(dtype=np.float64)
        good_interval = (np.isfinite(end) & np.isfinite(dur) & (end >= hh) & (dur >= 0)
                         & np.isclose(end - hh, dur, rtol=1e-5, atol=1e-4))
        after = good_interval & (end >= LIMIT_H)
        counters["CONT_invalid_interval_dropped"] += int((~good_interval).sum())
        counters["CONT_end_after_168_dropped"] += int(after.sum())
        keep = good_interval & (end < LIMIT_H)
        vals = dur
        units = pd.Series(["h"]*len(d), dtype="string")
    else:
        raise ValueError(kind)
    if not np.any(keep):
        return None
    idx = np.flatnonzero(keep)
    counters[f"{kind}_events_kept"] += len(idx)
    return (idv[idx], hh[idx], names.iloc[idx].tolist(),
            vals[idx], units.iloc[idx].tolist())

class EventDictionary:
    def __init__(self):
        self.mapping = {}
        self.rows = []
    def encode(self, typ, names, units):
        # Factorize the batch's unique (NAME, UNIT) pairs first, rather than
        # looping through ~1 billion individual observations in Python.
        local_codes, unique_pairs = pd.factorize(
            pd.MultiIndex.from_arrays([names, units]), sort=False)
        local_to_global = np.empty(len(unique_pairs), dtype=np.int32)
        for i, (name, unit) in enumerate(unique_pairs.tolist()):
            key = (typ, str(name), str(unit))
            eid = self.mapping.get(key)
            if eid is None:
                eid = len(self.rows) + 1
                if eid > 65535:
                    raise RuntimeError("Too many event types; EVENT_ID uint16 overflow")
                self.mapping[key] = eid
                self.rows.append({"EVENT_ID": eid, "TYPE": key[0], "NAME": key[1], "UNIT": key[2]})
            local_to_global[i] = eid
        return local_to_global[local_codes]

class NumericParquetBuckets:
    """Buffered ZSTD Parquet writes, keeps a bounded number of writers open."""
    def __init__(self, root, n_buckets, prefix, buffer_rows, level, pa, pq):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.n = n_buckets
        self.prefix = prefix
        self.min_rows = buffer_rows
        self.level = level
        self.pa, self.pq = pa, pq
        self.schema = pa.schema([("SAMPLE_ID", pa.int32()), ("HOURS", pa.float64()),
                                 ("EVENT_ID", pa.uint16()), ("VALUE", pa.float64())])
        self.frames = [[] for _ in range(n_buckets)]
        self.lens = [0]*n_buckets
        self.writers = [None]*n_buckets
        self.counts = [0]*n_buckets
    def path(self, bucket):
        return self.root / f"{self.prefix}{bucket:04d}.parquet"
    def append(self, frame, groups):
        if frame is None or len(frame) == 0:
            return
        groups = np.asarray(groups)
        for buck in np.unique(groups):
            b = int(buck)
            f = frame.iloc[np.flatnonzero(groups == buck)]
            self.frames[b].append(f)
            self.lens[b] += len(f)
            if self.lens[b] >= self.min_rows:
                self.flush(b)
    def flush(self, b):
        if self.lens[b] == 0:
            return
        import pyarrow as pa
        f = pd.concat(self.frames[b], ignore_index=True)
        # pandas NaN for PROC becomes a Parquet NULL; non-missing VALUE is float64.
        table = pa.Table.from_pandas(f, schema=self.schema, preserve_index=False)
        if self.writers[b] is None:
            self.writers[b] = self.pq.ParquetWriter(str(self.path(b)), self.schema,
                         compression="zstd", compression_level=self.level,
                         use_dictionary=["EVENT_ID"], write_statistics=True)
        self.writers[b].write_table(table, row_group_size=65536)
        self.counts[b] += len(f)
        self.frames[b].clear()
        self.lens[b] = 0
    def close(self):
        for b in range(self.n):
            self.flush(b)
            if self.writers[b] is not None:
                self.writers[b].close()
                self.writers[b] = None


def event_frame(ids, hours, events, vals):
    return pd.DataFrame({"SAMPLE_ID": np.asarray(ids, dtype=np.int32),
                         "HOURS": np.asarray(hours, dtype=np.float64),
                         "EVENT_ID": np.asarray(events, dtype=np.uint16),
                         "VALUE": np.asarray(vals, dtype=np.float64)})

def scan_and_shard(stage1, dbs, stay_maps, med_policy, work, args, dictionary, pa, pq):
    stats, obs_units = Counter(), {}
    primary = NumericParquetBuckets(work/"primary", args.primary_buckets,
                                     "p", args.buffer_rows, args.zstd_level, pa, pq)
    try:
        for db in tqdm(dbs, desc="[2/3] Read + compressed sharding", unit="db"):
            local = stay_maps.get(db, {})
            if not local:
                continue
            filter_stays = list(local) if args.max_stays and len(local) <= 5000 else None
            for kind, filename, cols in SOURCE_INPUTS:
                path = stage1/db/"Input"/filename
                with tqdm(desc=f"  {db} {kind} [0,168h)", unit="rows", unit_scale=True,
                          leave=False) as bar:
                    for df in iter_stage1_batches(path, cols, args.batch_size, LIMIT_H, filter_stays):
                        bar.update(len(df))
                        result = convert_events(df, local, kind, med_policy, obs_units, stats)
                        if result is None:
                            continue
                        sids, hours, names, values, units = result
                        eids = dictionary.encode(kind, names, units)
                        output = event_frame(sids, hours, eids, values)
                        groups = (sids.astype(np.int64)-1) % args.primary_buckets
                        primary.append(output, groups)
    finally:
        primary.close()
    return stats, obs_units, primary.counts

def finalize_shards(work, final, args, expected_rows, pa, pq):
    """One primary bucket at a time; no large raw TSV and no 450k small files.

    Secondary groups are constructed so final shard id is:
      p + primary_buckets * s, s = (sid-1)//primary_buckets % secondary_buckets
    Each final shard is sorted by SAMPLE_ID/HOURS/EVENT_ID; Parquet rowgroup
    min/max permits efficient sample-id predicate pushdown later.
    """
    folder = final / "events"
    folder.mkdir(parents=True, exist_ok=True)
    total = 0
    counts_by_type = Counter()
    for p in tqdm(range(args.primary_buckets), desc="[3/3] Final compressed shards", unit="bucket"):
        source = work/"primary"/f"p{p:04d}.parquet"
        if not source.exists():
            continue
        secondary_dir = work/"secondary"
        sb = NumericParquetBuckets(secondary_dir, args.secondary_buckets,
                                   f"p{p:04d}_s", args.buffer_rows, args.zstd_level, pa, pq)
        try:
            reader = pq.ParquetFile(str(source))
            for batch in reader.iter_batches(batch_size=args.batch_size):
                f = batch.to_pandas()
                route = ((f["SAMPLE_ID"].to_numpy(dtype=np.int64)-1)//args.primary_buckets) % args.secondary_buckets
                sb.append(f, route)
        finally:
            sb.close()
        reader.close()  # Close Windows file handle before deleting compressed scratch.
        source.unlink()
        for s in range(args.secondary_buckets):
            tmp = sb.path(s)
            if not tmp.exists():
                continue
            shard = p + args.primary_buckets*s
            # The default 64*16 shards each hold ~0.1% of all events.
            reader = pq.ParquetFile(str(tmp))
            nrows = reader.metadata.num_rows
            if nrows > args.max_shard_rows:
                raise MemoryError(f"Intermediate shard p={p}, s={s} has {nrows:,} rows, above "
                                  f"--max-shard-rows={args.max_shard_rows:,}. "
                                  "Increase --secondary-buckets and rerun cleanly.")
            frames = [batch.to_pandas() for batch in reader.iter_batches(batch_size=args.batch_size)]
            data = pd.concat(frames, ignore_index=True)
            data.sort_values(["SAMPLE_ID", "HOURS", "EVENT_ID"], kind="mergesort", inplace=True)
            if not data["HOURS"].between(0, LIMIT_H, inclusive="left").all():
                raise ValueError(f"Invalid time in sorted shard {shard}")
            table = pa.Table.from_pandas(data, schema=sb.schema, preserve_index=False)
            pq.write_table(table, folder/f"part-{shard:04d}.parquet", compression="zstd",
                           compression_level=args.zstd_level, use_dictionary=["EVENT_ID"],
                           write_statistics=True, row_group_size=65536)
            total += len(data)
            reader.close()  # Windows does not permit deleting an open Parquet file.
            tmp.unlink()
            del frames, data, table
    if total != expected_rows:
        raise RuntimeError(f"Compressed parquet count mismatch: produced={total:,} scanned={expected_rows:,}")
    return total

def args_parser():
    a = argparse.ArgumentParser(description="Build compressed, sample-addressable Stage2data/INPUT (version 1)")
    a.add_argument("--stage1-root", default="Stage1data")
    a.add_argument("--out", default="Stage2data")
    a.add_argument("--medication-policy", default="mapping/Medication_Unit_Selection.csv")
    a.add_argument("--dbs", nargs="+", default=list(DBS))
    a.add_argument("--max-stays", type=int, default=0, help="0=all; pilot e.g. 50")
    a.add_argument("--batch-size", type=int, default=100000)
    a.add_argument("--buffer-rows", type=int, default=20000)
    a.add_argument("--primary-buckets", type=int, default=64)
    a.add_argument("--secondary-buckets", type=int, default=16)
    a.add_argument("--max-shard-rows", type=int, default=5000000)
    a.add_argument("--zstd-level", type=int, default=9, help="1-15, higher compresses more slowly")
    a.add_argument("--overwrite", action="store_true")
    a.add_argument("--self-test", action="store_true")
    return a.parse_args()

def self_test():
    f = static_fields({"AGE":"65", "GENDER":"male", "RACE_ETHNICITY":"WHITE", "ADMISSION_TYPE":"EMERGENCY DEPARTMENT", "ICU_TYPE":"MICU", "PRIOR_ICU_STAYS":"-1"}, "eICU")
    assert f["ADMISSION_TYPE"] == "ORIGIN_ED" and f["ICU_TYPE"] == "MEDICAL" and f["PRIOR_ICU_STAYS"] is None
    assert static_fields({"ICU_TYPE":"INIC"}, "SICDB")["ICU_TYPE"] == "UNKNOWN"
    sample = pd.DataFrame({"STAY":["X","X","X"], "HOURS":[1.0,2.0,3.0],
                           "NAME":["DrugA"]*3, "VALUE":[2.0,5.0,np.nan],
                           "UNIT":["mg", "ml/min", None],
                           "QUANTITY_TYPE":["DOSE_MASS", "RATE_VOLUME", None]})
    a = convert_events(sample, {"X":1}, "MED", {"DrugA":("DOSE_MASS", "mg")}, {}, Counter())
    assert len(a[0]) == 1 and float(a[3][0]) == 2.0 and a[4] == ["mg"]
    cont = pd.DataFrame({"STAY":["X", "X"], "HOURS":[10., 160.], "NAME":["Vent", "Vent"],
                          "END_HOURS":[40.,180.], "DURATION_HOURS":[30.,20.]})
    b = convert_events(cont,{"X":1},"CONT",{}, {}, Counter())
    assert len(b[0]) == 1 and b[4] == ["h"] and float(b[3][0]) == 30.
    d = EventDictionary()
    assert d.encode("OBS",["Heart Rate","Heart Rate"],["bpm","bpm"]).tolist() == [1,1]
    assert d.encode("PROC",["Intubation"],[""]).tolist() == [2]
    assert ((np.array([1,65,1025])-1) % 64).tolist() == [0,0,0]
    print("SELF-TEST PASS: Static, Medication dominant unit, CONT, event dictionary, shards")

def main():
    args = args_parser()
    if args.self_test:
        self_test()
        return
    if (args.batch_size<=0 or args.buffer_rows<=0 or args.primary_buckets<=0 or
        args.secondary_buckets<=0 or args.max_shard_rows<=0 or args.max_stays<0 or
        not 1<=args.zstd_level<=15 or args.primary_buckets*args.secondary_buckets>65536):
        raise ValueError("Invalid arguments")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:
        raise RuntimeError("pip install pyarrow pandas numpy tqdm") from e
    if not pa.Codec.is_available("zstd"):
        raise RuntimeError("Your pyarrow build has no ZSTD support")
    root = Path(args.stage1_root).resolve()
    out = Path(args.out).resolve()
    dbs = []
    for raw in args.dbs:
        name = next((x for x in DBS if x.lower() == raw.lower()), None)
        if name is None:
            raise ValueError(f"Unknown DB: {raw}")
        if name not in dbs:
            dbs.append(name)
    output_input = out/"INPUT"
    targets = [output_input, out/"train_test.csv", out/"build_report.json"]
    scratch = out/"_input_build_tmp"
    if scratch.exists():
        raise FileExistsError(f"Unfinished scratch directory exists: {scratch}. Delete it manually only after confirming it is no longer needed.")
    if any(p.exists() for p in targets) and not args.overwrite:
        raise FileExistsError("Step1 data already exists. Remove specific existing outputs or use --overwrite")
    out.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(out).free / (1024**3)
    print(f"Free disk at output location: {free_gib:.1f} GiB. Peak scratch + final size depends on real compression.", flush=True)
    scratch.mkdir()
    print(f"Input Stage1: {root}\nOutput compressed: {output_input}\nDBs: {','.join(dbs)}")
    print("No TXT and no task Labels; only [0,168h). ZSTD Parquet shards + event dictionary.", flush=True)
    print("Scratch files are compressed Parquet and deleted progressively in phase 3.", flush=True)
    try:
        total_shards = args.primary_buckets*args.secondary_buckets
        registry, statics, maps = build_registry(root, dbs, args.max_stays, total_shards)
        chosen, policy_info = load_medication_policy(Path(args.medication_policy).resolve())
        print(f"Stays={len(registry):,}, medication selected={len(chosen)}. Reusing policy, no selection scan.", flush=True)
        dict_events = EventDictionary()
        counters, obs_units, rows_primary = scan_and_shard(root, dbs, maps, chosen,
                                     scratch, args, dict_events, pa, pq)
        expected = sum(counters[f"{typ}_events_kept"] for typ in ("OBS", "MED", "PROC", "CONT"))
        if sum(rows_primary) != expected:
            raise RuntimeError("Primary shard rows != kept event rows")
        staging = scratch/"assembled"
        staging.mkdir()
        produced = finalize_shards(scratch, staging, args, expected, pa, pq)
        # Static stored separately and transparently recovered by SAMPLE_ID.
        sf = pd.DataFrame(statics)
        sf["SAMPLE_ID"] = sf["SAMPLE_ID"].astype(np.int32)
        sf["PRIOR_ICU_STAYS"] = pd.array(sf["PRIOR_ICU_STAYS"], dtype="Int32")
        pq.write_table(pa.Table.from_pandas(sf, preserve_index=False), staging/"static.parquet",
                       compression="zstd", compression_level=args.zstd_level, row_group_size=65536)
        with (staging/"event_types.csv").open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["EVENT_ID", "TYPE", "NAME", "UNIT"])
            wr.writeheader()
            wr.writerows(dict_events.rows)
        input_manifest = {
            "version": "1", "format": "compressed_parquet_zstd_dictionary",
            "num_samples":len(registry), "num_events":produced,
            "schema_events":{"SAMPLE_ID":"int32", "HOURS":"float64", "EVENT_ID":"uint16", "VALUE":"nullable_float64"},
            "event_dictionary":"event_types.csv", "static":"static.parquet", "shard_directory":"events",
            "primary_buckets":args.primary_buckets, "secondary_buckets":args.secondary_buckets,
            "shard_formula":"((SAMPLE_ID-1)%primary_buckets) + primary_buckets*((SAMPLE_ID-1)//primary_buckets%secondary_buckets)",
            "window":"0<=HOURS<168", "unit_policy_sha256":policy_info["sha256"],
            "continuous_temporal_warning":"CONT event VALUE is final duration at start; mask where HOURS+VALUE>CUTOFF when using past-only inputs.",
            "medication":"Keep only dominant numeric NAME+QUANTITY_TYPE+UNIT; drop all name-only/minority records.",
            "raw_source":"Stage1data unchanged", "task_labels":"excluded",
            "sort":"Each final Parquet shard sorted SAMPLE_ID/HOURS/EVENT_ID; read with SAMPLE_ID predicate pushdown.",
        }
        (staging/"manifest.json").write_text(json.dumps(input_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        with (scratch/"train_test.csv").open("w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(registry[0]))
            wr.writeheader()
            wr.writerows(registry)
        report = {
            "status":"COMPLETE", "input_version":1, "num_samples":len(registry),
            "event_rows":produced, "train_stays":sum(r["PARTITION"]=="train" for r in registry),
            "test_stays":sum(r["PARTITION"]=="test" for r in registry),
            "event_kinds":{k:int(counters[f"{k}_events_kept"]) for k in ("OBS","MED","PROC","CONT")},
            "other_counts":dict(counters), "num_types":len(dict_events.rows),
            "medication_unit_policy":policy_info,
            "note":"Keep original Stage1 train/test; patient-level overlap may remain. CONT duration can leak future information if used before treatment end.",
        }
        report["compressed_output_bytes"] = int(sum(x.stat().st_size for x in staging.rglob("*") if x.is_file()))
        report["compressed_output_gib"] = round(report["compressed_output_bytes"]/(1024**3), 3)
        (scratch/"build_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        # Install only after successful validation. Other Stage2data subfolders untouched.
        if args.overwrite:
            for p in targets:
                if p.is_dir():shutil.rmtree(p)
                elif p.exists():p.unlink()
        staging.replace(output_input)
        (scratch/"train_test.csv").replace(out/"train_test.csv")
        (scratch/"build_report.json").replace(out/"build_report.json")
        shutil.rmtree(scratch)
        print(f"\nCOMPLETE: {len(registry):,} logical samples; {produced:,} events in compressed Parquet.")
        print(f"Saved: {output_input}\nMapping: {out/'train_test.csv'}")
        print("Read by SAMPLE_ID with read_stage2_compressed_input.py")
    except Exception:
        print(f"\nFAILED: Stage1 unchanged. Intermediate compressed Parquet may remain: {scratch}", file=sys.stderr)
        raise

if __name__ == "__main__":
    main()
