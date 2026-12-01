#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build CCMedFM pretraining INPUT from the FINAL HarmoICU/dataset/INPUT.

Output (no LABEL, no per-patient TXT files):
  CCMedFM/dataset/
    data/part-000.parquet ... (64 files by default)
    event_types.csv              # EVENT_ID = model token ID, 0 reserved for PAD
    type_embeddings.npy          # [max(EVENT_ID)+1, 768], indexed by EVENT_ID
    manifest.json                # schema, normalization, provenance, split semantics

Each stay stores a single normalized event payload in variable-major order plus
TWO precomputed views in CSR-like indexing. Time-view refers to event indices:

  Variable-first:
    v_id / v_time / v_value, grouped by (var_ids, var_ptr)
    variable group k => v_time[var_ptr[k]:var_ptr[k+1]], same for v_value
  Time-first:
    patch_hour / patch_ptr / patch_event_idx
    patch k => event indices patch_event_idx[patch_ptr[k]:patch_ptr[k+1]]
    time view's (event_id,value) = v_id[idx],v_value[idx]

No empty hourly patches are generated. patch_hour is ORIGINAL 0-based hour (0..47):
if there are events only at hours 0 and 2, patches are [0,2], not [0,1].

IMPORTANT:
 * Does not use LABEL. Original TRAIN/TEST partition is preserved as metadata
   (split=0 TRAIN, split=1 TEST); self-supervised pretraining must use split=0.
 * Normalization parameters are loaded from the existing TRAIN-fitted baseline
   robust_stats.json (parameters.event_ids/p1/p99/median/scale).
   MED/CONT are signed_log1p-transformed, exactly as baseline normalization.py;
   'scale' retains the baseline's safe fallback for zero-IQR features.
   The converter never refits on TEST.
 * Existing BioLORD rows MUST be aligned using type_embedding_index.csv ROW_INDEX;
   never assume row_number = EVENT_ID-1.
 * Final source must be HarmoICU/dataset (0 <= HOURS < 48), NOT Stage2data.

Dependencies: pip install numpy pandas pyarrow tqdm
Example (run with this file inside CCMedFM/):
    python build_ccmedfm_dataset.py \
        --stats ../baseline/cache/normalization/robust_stats.json \
        --embedding-index /PATH/type_embedding_index.csv \
        --embedding-matrix /PATH/type_embeddings.npy

If files are in the expected locations, the three flags are autodetected.
Use --overwrite to explicitly rebuild output shards when inputs/settings change.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

VERSION = "ccmedfm-input-baseline-normalization-20261115"
NO_VALUE = -4.0                      # strictly outside numerical clip [-3,3]
NORM_CLIP = 3.0
HOURS_MAX = 48
PAD_ID = 0
ALLOWED_TYPES = {"OBS", "MED", "PROC", "CONT"}

ICU_TYPES = [
    "OTHER_UNKNOWN", "MEDICAL_ICU", "SURGICAL_TRAUMA_ICU", "CARDIAC_ICU",
    "NEURO_ICU", "MIXED_GENERAL_ICU", "STEP_DOWN_OR_NON_ICU",
]
ICU_TYPE_TO_ID = {v: i for i, v in enumerate(ICU_TYPES)}
GENDER_TO_ID = {"UNKNOWN": 0, "MALE": 1, "FEMALE": 2}

STAY_SCHEMA = pa.schema([
    pa.field("sample_id", pa.int64()),
    pa.field("split", pa.uint8()),     # 0=TRAIN, 1=TEST (metadata, not target)
    pa.field("source_db", pa.string()),
    pa.field("age", pa.float32()),    # AGE / 100, -1 if missing
    pa.field("gender", pa.uint8()),  # 0=UNKNOWN, 1=MALE, 2=FEMALE
    pa.field("icu_type", pa.uint8()),
    pa.field("var_ids", pa.list_(pa.uint16())),
    pa.field("var_ptr", pa.list_(pa.uint32())),
    pa.field("v_id", pa.list_(pa.uint16())),
    pa.field("v_time", pa.list_(pa.float32())),
    pa.field("v_value", pa.list_(pa.float32())),
    pa.field("patch_hour", pa.list_(pa.uint8())),
    pa.field("patch_ptr", pa.list_(pa.uint32())),
    pa.field("patch_event_idx", pa.list_(pa.uint32())),
])


def fail(message: str):
    raise RuntimeError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip()).casefold()


def finite_float(x, default=None):
    try:
        f = float(x)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def first_existing(paths: list[Path], label: str) -> Path:
    existing = [p for p in paths if p.is_file()]
    if not existing:
        fail(f"Cannot find {label}. Specify its path explicitly with the corresponding CLI flag.")
    return existing[0]


def find_auto_index(project: Path, harmo: Path) -> Path:
    dirs = [
        project, project / "embedding", project / "embeddings",
        harmo, harmo / "embedding", harmo / "embeddings", harmo / "Embedding",
        harmo / "dataset", harmo.parent / "embedding", harmo.parent / "embeddings",
    ]
    matches = set()
    for d in dirs:
        if not d.is_dir():
            continue
        matches.update(p.resolve() for p in d.glob("*type_embedding_index*.csv"))
        if d != harmo:
            matches.update(p.resolve() for p in d.glob("**/type_embedding_index.csv"))
    if len(matches) != 1:
        fail(f"Expected exactly 1 type_embedding_index.csv; found {len(matches)}. "
             "Specify --embedding-index explicitly. Candidates: " + str(sorted(map(str, matches))[:15]))
    return next(iter(matches))


def find_auto_matrix(index_path: Path) -> Path:
    folder = index_path.parent
    matches = [p for p in folder.glob("*.npy") if "type" in p.stem.lower() and "emb" in p.stem.lower()]
    matches += [p for p in folder.glob("*.npz") if "type" in p.stem.lower() and "emb" in p.stem.lower()]
    if len(matches) != 1:
        fail(f"Found {len(matches)} plausible type embedding matrices beside {index_path}. "
             "Specify --embedding-matrix explicitly. " + str(matches))
    return matches[0]


def load_dictionary(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    required = {"EVENT_ID", "TYPE", "NAME", "UNIT"}
    if not required.issubset(frame.columns):
        fail(f"event_types.csv must have {sorted(required)}; got {list(frame.columns)}")
    frame = frame[["EVENT_ID", "TYPE", "NAME", "UNIT"]].copy()
    frame["EVENT_ID"] = pd.to_numeric(frame["EVENT_ID"], errors="raise").astype("int32")
    frame["TYPE"] = frame["TYPE"].astype(str).str.upper().str.strip()
    frame["NAME"] = frame["NAME"].astype(str).str.strip()
    if frame.EVENT_ID.duplicated().any() or not set(frame.TYPE).issubset(ALLOWED_TYPES):
        fail("Invalid EVENT_ID duplicates or unexpected TYPE in event_types.csv")
    ids = sorted(int(x) for x in frame.EVENT_ID)
    if ids != list(range(1, len(ids) + 1)):
        fail("Expected official 1..N EVENT_IDs, so 0 can be PAD. Refuse silent renumbering.")
    if len(frame) != 226:
        print(f"WARNING: event type count is {len(frame)}, not the previously audited 226.")
    return frame.sort_values("EVENT_ID").reset_index(drop=True)


def load_raw_matrix(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if len(z.files) != 1:
                fail(f"NPZ {path} has multiple keys {z.files}; provide a single-array .npy file.")
            arr = z[z.files[0]]
    else:
        fail("Embedding matrix must be .npy or a single-array .npz")
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.number):
        fail(f"Embeddings must be a 2D numeric matrix; got shape {arr.shape}")
    if not np.isfinite(arr).all():
        fail("Embedding matrix has NaN/Inf")
    return np.asarray(arr, dtype=np.float32)


def align_embeddings(dictionary: pd.DataFrame, index_path: Path,
                     matrix_path: Path) -> np.ndarray:
    idx = pd.read_csv(index_path, encoding="utf-8-sig", keep_default_na=False)
    idx.columns = [str(c).strip().upper() for c in idx.columns]
    if "ROW_INDEX" not in idx.columns:
        fail(f"{index_path} needs ROW_INDEX (as reported by the BioLORD audit). "
             f"Found {list(idx.columns)}")
    idx["ROW_INDEX"] = pd.to_numeric(idx["ROW_INDEX"], errors="raise").astype(int)
    raw = load_raw_matrix(matrix_path)
    if len(idx) != raw.shape[0]:
        fail(f"Index has {len(idx)} rows but embedding matrix has {raw.shape[0]}")
    if set(idx.ROW_INDEX) == set(range(raw.shape[0])):
        offset = 0
    elif set(idx.ROW_INDEX) == set(range(1, raw.shape[0] + 1)):
        offset = 1
    else:
        fail("ROW_INDEX must cover all embedding rows once (0-based or 1-based)")

    # Prefer EVENT_ID, but always cross-check available TYPE and NAME.
    if "EVENT_ID" in idx.columns:
        idx["EVENT_ID"] = pd.to_numeric(idx["EVENT_ID"], errors="raise").astype(int)
        pairs = idx
    elif "TYPE" in idx.columns and "NAME" in idx.columns:
        by_type_name = {(norm_text(r.TYPE), norm_text(r.NAME)): int(r.EVENT_ID)
                        for r in dictionary.itertuples(index=False)}
        idx["EVENT_ID"] = [by_type_name.get((norm_text(t), norm_text(n)), -1)
                           for t, n in zip(idx.TYPE, idx.NAME)]
        pairs = idx
    else:
        fail("Embedding index needs EVENT_ID or both TYPE and NAME to safely map IDs; "
             "same-name OBS/MED concepts must not be merged.")
    if pairs.EVENT_ID.duplicated().any() or set(pairs.EVENT_ID) != set(dictionary.EVENT_ID):
        fail("Embedding index EVENT_IDs do not exactly match event_types.csv")
    d_by_id = dictionary.set_index("EVENT_ID")
    aligned = np.zeros((int(dictionary.EVENT_ID.max()) + 1, raw.shape[1]), dtype=np.float32)
    for row in pairs.itertuples(index=False):
        eid = int(row.EVENT_ID)
        reference = d_by_id.loc[eid]
        if "TYPE" in idx.columns and norm_text(row.TYPE) != norm_text(reference.TYPE):
            fail(f"Embedding mismatch: EVENT_ID={eid} TYPE {row.TYPE!r} != {reference.TYPE!r}")
        if "NAME" in idx.columns and norm_text(row.NAME) != norm_text(reference.NAME):
            fail(f"Embedding mismatch: EVENT_ID={eid} NAME {row.NAME!r} != {reference.NAME!r}")
        aligned[eid] = raw[int(row.ROW_INDEX) - offset]
    if not np.isfinite(aligned).all() or (np.linalg.norm(aligned[1:], axis=1) < 1e-8).any():
        fail("Embedding alignment produced invalid/zero vectors")
    return aligned


# ---- Train-fitted baseline normalization --------------------------------------------------

def load_normalization(path: Path, dictionary: pd.DataFrame) -> dict[int, dict]:
    """Load EXACT baseline/normalization.py JSON schema, not guessed formats.

    Baseline record['parameters'] contains parallel ordered arrays:
      event_ids, p1, p99, median, scale, sample_counts.
    `scale` is IQR except for low-variation features, where baseline uses
    max((P99-P1)/6, 1e-3). Never replace `scale` with a guessed IQR.
    """
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(record, dict) or not isinstance(record.get("parameters"), dict):
        fail(f"{path} is not baseline RobustNormalizer cache: missing 'parameters' object")
    params = record["parameters"]
    required = ("event_ids", "p1", "p99", "median", "scale")
    missing = [k for k in required if k not in params]
    if missing:
        fail(f"{path} missing baseline parameters: {missing}; got {list(params)}")

    official_ids = dictionary.EVENT_ID.astype(int).tolist()
    try:
        ids = [int(x) for x in params["event_ids"]]
    except (TypeError, ValueError) as exc:
        fail(f"Unable to parse parameters.event_ids: {exc}")
    # Same check as RobustNormalizer.__init__, prevents wrong variable scaling.
    if ids != official_ids:
        fail(f"Normalization vocabulary/order differs from INPUT/event_types.csv. "
             f"stats n={len(ids)}, source n={len(official_ids)}, "
             f"head stats={ids[:8]} vs source={official_ids[:8]}")
    n = len(ids)
    arrays = {}
    for key in ("p1", "p99", "median", "scale"):
        arr = np.asarray(params[key], dtype=np.float32)
        if arr.ndim != 1 or arr.size != n or not np.isfinite(arr).all():
            fail(f"Invalid baseline parameters.{key}: shape={arr.shape}, expected ({n},) finite")
        arrays[key] = arr
    if (arrays["scale"] <= 0).any():
        fail("Baseline normalization scale contains non-positive values")
    if (arrays["p1"] > arrays["p99"]).any():
        fail("Baseline P1 exceeds P99 for some event IDs")

    counts = params.get("sample_counts", [None] * n)
    if len(counts) != n:
        fail("Normalization sample_counts length mismatch")
    type_by_id = dict(zip(dictionary.EVENT_ID.astype(int), dictionary.TYPE.astype(str)))
    stats = {}
    no_samples = []
    for i, eid in enumerate(ids):
        group = type_by_id[eid]
        if group != "PROC":
            if counts[i] is not None and int(counts[i]) == 0:
                # Baseline explicitly uses [-3,3], median 0, scale 1 when
                # it had no training values. Reuse *exactly* that fallback.
                no_samples.append(eid)
            stats[eid] = {k: float(arrays[k][i]) for k in arrays}
    print(f"[normalization] Loaded baseline format for {n} event types; "
          f"numeric={len(stats)}, PROC={n-len(stats)}, "
          f"zero-sample TRAIN fallback={len(no_samples)}", flush=True)
    if no_samples:
        print(f"[normalization] Baseline zero-sample EVENT_IDs: {no_samples[:30]}" +
              (" ..." if len(no_samples)>30 else ""), flush=True)
    return stats


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Same expression as baseline._signed_log1p; work in float32."""
    return np.sign(x) * np.log1p(np.abs(x))


def normalize_values(event_ids: np.ndarray, raw: np.ndarray,
                     type_by_id: dict[int, str], stats: dict[int, dict],
                     counters: Counter) -> np.ndarray:
    """Match baseline RobustNormalizer.transform_positions for finite numbers.

    Exception by design: no-value events are set to -4, not a fabricated dose
    or a 1.0 binary PROC indicator. PROC presence is represented by its token ID.
    This preserves the user's desired explicit no-value marker and keeps normal
    numeric values in [-3,3]. No normalization is computed from TEST.
    """
    out = np.full(raw.shape, NO_VALUE, dtype=np.float32)
    if not len(event_ids):
        return out
    if np.any(event_ids[1:] < event_ids[:-1]):
        fail("normalize_values needs event IDs sorted")
    starts = np.r_[0, np.flatnonzero(event_ids[1:] != event_ids[:-1]) + 1, len(event_ids)]
    for lo, hi in zip(starts[:-1], starts[1:]):
        eid = int(event_ids[lo])
        group = type_by_id[eid]
        counters[f"{group}_events"] += int(hi-lo)
        if group == "PROC":
            counters["no_numeric_proc"] += int(hi-lo)
            continue
        span = np.asarray(raw[lo:hi], dtype=np.float32)
        valid = np.isfinite(span)
        counters["no_numeric_other"] += int((~valid).sum())
        if not valid.any():
            continue
        if eid not in stats:
            fail(f"Missing baseline parameters for {group} EVENT_ID={eid}")
        stat = stats[eid]
        values = span[valid].copy()
        # Baseline normalization.py uses signed_log1p for MED and CONT.
        if group in ("MED", "CONT"):
            values = signed_log1p(values)
        clipped = np.clip(values, np.float32(stat["p1"]), np.float32(stat["p99"]))
        values = np.clip((clipped - np.float32(stat["median"])) / np.float32(stat["scale"]),
                         np.float32(-3.0), np.float32(3.0))
        segment_out = out[lo:hi]
        segment_out[valid] = values
    if not np.isfinite(out).all():
        fail("Normalization produced NaN/Inf")
    return out


# ---- Inputs / row construction -------------------------------------------------------------

def shard_number(value) -> int:
    s = str(value).strip()
    # Accept 0, 0000, part-0000.parquet, INPUT/events/part-0000.parquet.
    m = re.search(r"(?:part[-_])?(\d+)(?:\.parquet)?$", s, flags=re.I)
    if not m:
        fail(f"Unknown EVENT_SHARD representation: {value!r}")
    return int(m.group(1))


def load_registry(dataset: Path):
    frame = pd.read_csv(dataset / "train_test.csv", usecols=[
        "SAMPLE_ID", "PARTITION", "EVENT_SHARD", "SOURCE_DB"], low_memory=False)
    if frame.SAMPLE_ID.isna().any() or frame.SAMPLE_ID.duplicated().any():
        fail("Invalid SAMPLE_ID in train_test.csv")
    frame["PARTITION"] = frame.PARTITION.astype(str).str.upper().str.strip()
    if not set(frame.PARTITION).issubset({"TRAIN", "TEST"}):
        fail("Unexpected PARTITION in train_test.csv")
    by_id, by_shard = {}, defaultdict(set)
    for r in frame.itertuples(index=False):
        sid = int(r.SAMPLE_ID)
        sh = shard_number(r.EVENT_SHARD)
        by_id[sid] = (0 if r.PARTITION == "TRAIN" else 1, str(r.SOURCE_DB), sh)
        by_shard[sh].add(sid)
    return by_id, by_shard


def load_static(path: Path) -> dict[int, tuple[float, int, int]]:
    pf = pq.ParquetFile(path)
    cols = set(pf.schema_arrow.names)
    needed = {"SAMPLE_ID", "AGE", "GENDER", "ICU_TYPE"}
    if not needed.issubset(cols):
        fail(f"static.parquet missing: {sorted(needed - cols)}")
    frame = pq.read_table(path, columns=sorted(needed)).to_pandas()
    if frame.SAMPLE_ID.duplicated().any():
        fail("Duplicate SAMPLE_ID in static.parquet")
    out = {}
    for r in frame.itertuples(index=False):
        age = finite_float(r.AGE)
        age_norm = -1.0 if age is None else float(age / 100.0)
        gender = GENDER_TO_ID.get(str(r.GENDER).upper().strip(), 0)
        icu = ICU_TYPE_TO_ID.get(str(r.ICU_TYPE).upper().strip(), 0)
        out[int(r.SAMPLE_ID)] = (age_norm, gender, icu)
    return out


def build_stay(sid: int, hours: np.ndarray, eids: np.ndarray, raw_values: np.ndarray,
               registry: dict, statics: dict, type_by_id: dict, norm_stats: dict,
               counters: Counter) -> dict:
    if len(hours) < 1:
        fail(f"Empty event stay {sid}")
    if not np.isfinite(hours).all() or np.any(hours < 0) or np.any(hours >= HOURS_MAX):
        fail(f"Stay {sid}: outside official [0,48h) window")
    if any(int(eid) not in type_by_id for eid in np.unique(eids)):
        fail(f"Stay {sid}: unknown EVENT_ID")
    # Deterministic variable-major then time-major, keeps duplicated same-time observations.
    order = np.lexsort((hours, eids))
    ids = eids[order].astype(np.uint16, copy=False)
    ts = hours[order].astype(np.float32, copy=False)
    xs = normalize_values(ids, raw_values[order], type_by_id, norm_stats, counters)
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1].astype(np.uint32)
    var_ids = ids[starts]
    var_ptr = np.r_[starts, len(ids)].astype(np.uint32)

    # CSR for sparse hour patches; NEVER renumber original hours.
    hour_idx = np.floor(hours[order]).astype(np.uint8)
    t_order = np.argsort(hour_idx, kind="stable").astype(np.uint32)
    patch_hours, patch_counts = np.unique(hour_idx[t_order], return_counts=True)
    patch_ptr = np.r_[0, np.cumsum(patch_counts, dtype=np.uint32)].astype(np.uint32)
    if len(t_order) != len(ids) or patch_ptr[-1] != len(ids):
        fail(f"Stay {sid}: view index counts disagree")
    split, source_db, _shard = registry[sid]
    age, gender, icu_type = statics[sid]
    return {
        "sample_id": sid, "split": split, "source_db": source_db,
        "age": age, "gender": gender, "icu_type": icu_type,
        "var_ids": var_ids.tolist(), "var_ptr": var_ptr.tolist(),
        "v_id": ids.tolist(), "v_time": ts.tolist(), "v_value": xs.tolist(),
        "patch_hour": patch_hours.tolist(), "patch_ptr": patch_ptr.tolist(),
        "patch_event_idx": t_order.tolist(),
    }


def transform_one_shard(path: Path, expected: set[int], registry: dict,
                        statics: dict, type_by_id: dict,
                        norm_stats: dict, counters: Counter) -> pa.Table:
    table = pq.read_table(path, columns=["SAMPLE_ID", "HOURS", "EVENT_ID", "VALUE"])
    frame = table.to_pandas()
    if frame.empty:
        fail(f"Unexpected empty event shard: {path}")
    frame["SAMPLE_ID"] = pd.to_numeric(frame.SAMPLE_ID, errors="raise").astype(np.int64)
    frame["EVENT_ID"] = pd.to_numeric(frame.EVENT_ID, errors="raise").astype(np.int32)
    sid = frame.SAMPLE_ID.to_numpy()
    order = np.argsort(sid, kind="stable")
    sid = sid[order]
    hours = pd.to_numeric(frame.HOURS, errors="coerce").to_numpy(dtype=np.float64)[order]
    eids = frame.EVENT_ID.to_numpy(dtype=np.int32)[order]
    values = pd.to_numeric(frame.VALUE, errors="coerce").to_numpy(dtype=np.float64)[order]
    cut = np.r_[0, np.flatnonzero(sid[1:] != sid[:-1]) + 1, len(sid)]
    observed = set(map(int, sid[cut[:-1]]))
    if observed != expected:
        fail(f"Shard {path.name}: sample index mismatch. "
             f"Missing={list(expected - observed)[:8]}, extra={list(observed - expected)[:8]}")
    rows = []
    for start, end in zip(cut[:-1], cut[1:]):
        sample = int(sid[start])
        if sample not in statics:
            fail(f"Static information missing for SAMPLE_ID={sample}")
        rows.append(build_stay(sample, hours[start:end], eids[start:end], values[start:end],
                               registry, statics, type_by_id, norm_stats, counters))
    return pa.Table.from_pylist(rows, schema=STAY_SCHEMA)


def build_signature(dataset: Path, index_path: Path, matrix_path: Path,
                    stats_path: Path, input_files: list[Path], group_size: int) -> str:
    stamp = lambda p: (str(p.relative_to(dataset)) if p.is_relative_to(dataset)
                       else str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
    payload = {
        "version": VERSION, "group_size": group_size,
        "inputs": [stamp(p) for p in input_files],
        "registry": stamp(dataset / "train_test.csv"),
        "static": stamp(dataset / "INPUT" / "static.parquet"),
        "dictionary": sha256(dataset / "INPUT" / "event_types.csv"),
        "source_manifest": sha256(dataset / "INPUT" / "manifest.json")
                           if (dataset / "INPUT" / "manifest.json").is_file() else None,
        "index": sha256(index_path), "embedding_matrix": sha256(matrix_path),
        "norm_stats": sha256(stats_path),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def validate_existing(path: Path, build_sig: str, expected_rows: int) -> bool:
    if not path.exists():
        return False
    try:
        meta = pq.read_metadata(path)
        md = meta.metadata or {}
        return (md.get(b"ccmedfm_signature", b"").decode() == build_sig
                and meta.num_rows == expected_rows)
    except Exception:
        return False


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--source", type=Path, default=project.parent / "HarmoICU" / "dataset")
    parser.add_argument("--out", type=Path, default=project / "dataset")
    parser.add_argument("--stats", type=Path, help="existing TRAIN-fitted baseline robust_stats.json")
    parser.add_argument("--embedding-index", type=Path, help="BioLORD type_embedding_index.csv")
    parser.add_argument("--embedding-matrix", type=Path, help="BioLORD type_embeddings.npy")
    parser.add_argument("--input-per-part", type=int, default=16,
                        help="input shards packed into one output Parquet; 16 => 64 output files")
    parser.add_argument("--overwrite", action="store_true", help="explicitly rebuild output shards")
    parser.add_argument("--check-only", action="store_true", help="validate mappings and stats without writing dataset")
    args = parser.parse_args()
    source = args.source.resolve()
    out = args.out.resolve()
    harmo = source.parent
    input_dir = source / "INPUT"
    if not source.is_dir() or not (source / "train_test.csv").is_file():
        fail(f"Missing FINAL HarmoICU dataset: {source}")
    if args.input_per_part < 1:
        fail("--input-per-part must be >= 1")
    event_files = sorted((input_dir / "events").glob("part-*.parquet"))
    if not event_files:
        fail(f"No Parquet input events found under {input_dir / 'events'}")
    source_by_shard = {shard_number(p.name): p for p in event_files}
    if len(source_by_shard) != len(event_files):
        fail("Duplicate source shard number")
    index_path = args.embedding_index or find_auto_index(project, harmo)
    index_path = index_path.resolve()
    matrix_path = (args.embedding_matrix or find_auto_matrix(index_path)).resolve()
    stats_path = args.stats or first_existing([
        project.parent / "baseline" / "cache" / "normalization" / "robust_stats.json",
        harmo / "baseline" / "cache" / "normalization" / "robust_stats.json",
        project / "baseline" / "cache" / "normalization" / "robust_stats.json",
    ], "baseline TRAIN robust_stats.json")
    stats_path = stats_path.resolve()
    if not (index_path.is_file() and matrix_path.is_file() and stats_path.is_file()):
        fail("Embedding index/matrix or stats file does not exist; check the explicit flags")

    dictionary = load_dictionary(input_dir / "event_types.csv")
    type_by_id = {int(r.EVENT_ID): str(r.TYPE) for r in dictionary.itertuples(index=False)}
    embeddings = align_embeddings(dictionary, index_path, matrix_path)
    stats = load_normalization(stats_path, dictionary)
    registry, by_shard = load_registry(source)
    static = load_static(input_dir / "static.parquet")
    if set(registry) != set(static):
        fail("Registry and static SAMPLE_ID sets differ")
    if set(by_shard) != set(source_by_shard):
        fail("EVENT_SHARD values and source parquet filenames do not match")

    if args.check_only:
        print(f"[CHECK OK] {len(registry):,} stays; {len(dictionary)} EVENT_IDs; "
              f"embeddings={embeddings.shape}; normalization aligned; "
              f"input shards={len(event_files)}")
        return

    groups = [event_files[i:i + args.input_per_part]
              for i in range(0, len(event_files), args.input_per_part)]
    sig = build_signature(source, index_path, matrix_path, stats_path,
                          event_files, args.input_per_part)
    print(f"[CCMedFM] {len(registry):,} stays | {len(event_files)} source shards | "
          f"{len(groups)} output shards | {len(dictionary)} EVENT_IDs")
    print(f"[source] {source}")
    print(f"[stats]  {stats_path}")
    print(f"[BioLORD] {index_path} + {matrix_path} => {embeddings.shape}")

    output_files = [out / "data" / f"part-{i:03d}.parquet" for i in range(len(groups))]
    if out.exists() and not args.overwrite:
        for p, files in zip(output_files, groups):
            if p.exists():
                expected_rows = sum(len(by_shard[shard_number(f.name)]) for f in files)
                if not validate_existing(p, sig, expected_rows):
                    fail(f"Existing output is incompatible/incomplete: {p}. "
                         "Run with --overwrite to rebuild.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    if args.overwrite and (out / "manifest.json").is_file():
        (out / "manifest.json").unlink()

    # No raw BioLORD matrix nor index is physically moved; copy aligned vectors to output.
    # Other jobs may still need the original files.
    temp_emb = out / "type_embeddings.npy.tmp"
    with temp_emb.open("wb") as f:
        np.save(f, embeddings, allow_pickle=False)
    os.replace(temp_emb, out / "type_embeddings.npy")
    dictionary.to_csv(out / "event_types.csv", index=False, encoding="utf-8-sig")

    counters: Counter = Counter()
    for k, files in enumerate(tqdm(groups, desc="Converting shards", unit="part")):
        dst = output_files[k]
        rows_expected = sum(len(by_shard[shard_number(f.name)]) for f in files)
        if not args.overwrite and validate_existing(dst, sig, rows_expected):
            print(f"[resume] Validated completed {dst.name}; skipping")
            continue
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink()  # only temp from a previous interrupted run
        schema = STAY_SCHEMA.with_metadata({b"ccmedfm_signature": sig.encode(),
                                           b"format_version": VERSION.encode()})
        writer = pq.ParquetWriter(tmp, schema=schema, compression="zstd",
                                  compression_level=6, use_dictionary=["source_db"],
                                  write_statistics=True)
        n_rows = 0
        try:
            for p in files:
                shard = shard_number(p.name)
                converted = transform_one_shard(p, by_shard[shard], registry,
                                                static, type_by_id, stats, counters)
                converted = converted.replace_schema_metadata(schema.metadata)
                writer.write_table(converted, row_group_size=512)
                n_rows += converted.num_rows
            writer.close()
            if n_rows != rows_expected:
                fail(f"{dst.name}: {n_rows} rows vs expected {rows_expected}")
            if not validate_existing(tmp, sig, rows_expected):
                fail(f"Output Parquet verification failed for {tmp}")
            os.replace(tmp, dst)
        except BaseException:
            writer.close()
            if tmp.exists():
                tmp.unlink()
            raise

    # Only write final manifest when *all* output parts are valid.
    for p, files in zip(output_files, groups):
        expected_rows = sum(len(by_shard[shard_number(f.name)]) for f in files)
        if not validate_existing(p, sig, expected_rows):
            fail(f"Final output verification failed: {p}")
    info = {
        "format_version": VERSION,
        "build_signature": sig,
        "source": str(source),
        "normalization_source": str(stats_path),
        "normalization_sha256": sha256(stats_path),
        "normalization_stats_by_event_id": {str(k): v for k, v in sorted(stats.items())},
        "normalization": {
            "OBS": "baseline: clip P1/P99, (x-median)/scale, clip[-3,3]",
            "MED_CONT": "baseline: signed_log1p, clip P1/P99, (x-median)/scale, clip[-3,3]",
            "PROC": "NO_VALUE=-4 sentinel (presence by EVENT_ID), unlike baseline binary 1.0",
            "scale": "baseline IQR, or baseline max((P99-P1)/6,1e-3) fallback if IQR<=1e-6",
            "no_value_sentinel": NO_VALUE,
            "sentinel_requires_masking": True,
        },
        "n_stays": len(registry),
        "n_train": sum(s == 0 for s, _, _ in registry.values()),
        "n_test": sum(s == 1 for s, _, _ in registry.values()),
        "n_event_ids": len(dictionary),
        "embedding_shape": list(embeddings.shape),
        "embedding_indexing": "type_embeddings[EVENT_ID], ID=0 is PAD",
        "split": {"0": "TRAIN (eligible for self-supervised pretraining)",
                  "1": "TEST (DO NOT use for pretraining)"},
        "static": {"age": "AGE/100; -1 means missing", "gender": GENDER_TO_ID,
                   "icu_type": ICU_TYPE_TO_ID},
        "views": {
            "variable_first": "var_ids/var_ptr group v_id, v_time, v_value",
            "time_first": "patch_hour/patch_ptr group patch_event_idx; "
                          "v_id[index],v_value[index] are (variable,value)",
            "patch_hour": "real floor(HOURS), 0..47, only nonempty hours retained",
            "duplicate_observations": "kept (no value averaging)",
            "event_payload": "saved once; the two views share the same numeric events",
        },
        "parquet_files": len(groups),
        "source_shards": len(event_files),
        "converted_counters_for_this_invocation_only": dict(counters),
        "columns": STAY_SCHEMA.names,
    }
    tmp_info = out / "manifest.json.tmp"
    tmp_info.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_info, out / "manifest.json")
    print(f"DONE: {out} | {len(registry):,} stays, {len(groups)} output Parquet shards")
    print("Note: self-supervised training must use split=0. This conversion does not use labels.")


if __name__ == "__main__":
    main()
