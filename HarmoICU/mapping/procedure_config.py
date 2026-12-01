#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PRISM | Unified ICU Procedure Configuration

Place this file beside the final combined ``Mapping_procedure.csv``.

The mapping is the ONLY source of truth for (database, ITEMID) -> NAME +
PROCEDURE_TYPE. This config controls how to interpret patient-level rows.

EVENT:
    A verified completed procedure produces a binary occurrence (0/1).
    No count, dose, or duration is used as a feature.
CONTINUOUS:
    A verified completed record requires starttime and endtime.
    Duration is measured in HOURS, clipped to the selected ICU observation
    window, and overlapping segments are merged before summation.

STRICT data policy (agreed for the PRISM project):
    MIMIC3: PROCEDUREEVENTS_MV, statusdescription == FinishedRunning.
    MIMIC4: icu/procedureevents, statusdescription == FinishedRunning.
    NWICU: nw_icu/procedureevents; no status is allowed as this source is
           the performed-procedure event table, but an explicitly supplied
           non-FinishedRunning status is rejected.
    EHRSHOT / eICU / HIRID / INSPIRE / SICdb: NOT approved by the final
           strict mapping; all such event records are rejected.

    All events must have matching subject_id + ICU stay_id, valid timestamps,
    and starttime within that ICU stay. A CONTINUOUS interval must also have
    a positive length. Patient-level filters are ALWAYS re-applied even when
    a SOURCE_ID is listed in the Mapping.

No external dependencies. Does not read raw databases or overwrite files.
Example:
    from procedure_config import load_mapping, normalize_procedure_record

    mapping = load_mapping()  # reads Mapping_procedure.csv beside this file
    event = normalize_procedure_record(
        database="MIMIC4", record=raw_row,
        mapping=mapping,
        subject_id=subject_id, stay_id=stay_id,
        icu_intime=icu_intime, icu_outtime=icu_outtime,
        observation_start=icu_intime,
        observation_end=icu_intime + timedelta(hours=48),
    )
    # event is None when excluded; otherwise has NAME, PROCEDURE_TYPE,
    # starttime and optional endtime/duration_hours.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import re
from typing import Any, Mapping, Optional


MAPPING_FILE = Path(__file__).resolve().parent / "Mapping_procedure.csv"
DATABASE_COLUMNS = (
    "EHRSHOT", "eICU", "HIRID", "INSPIRE", "MIMIC3", "MIMIC4", "NWICU", "SICdb"
)
ALLOWED_DATABASES = frozenset(("MIMIC3", "MIMIC4", "NWICU"))
PROCEDURE_TYPES = frozenset(("EVENT", "CONTINUOUS"))
DURATION_UNIT = "hours"
SECONDS_PER_HOUR = 3600.0

# Config only; no numerical normalization, unit bins, or dosage rules needed.
PROCEDURE_CONFIG = {
    "EVENT": {
        "feature": "binary", "values": (0, 1),
        "requires_endtime": False, "requires_duration": False,
    },
    "CONTINUOUS": {
        "feature": "binary_plus_duration", "values": (0, 1),
        "requires_endtime": True, "requires_positive_duration": True,
        "duration_unit": DURATION_UNIT,
        "clip_to_icu_and_observation_window": True,
        "merge_overlapping_intervals": True,
    },
}

SOURCE_CONFIG = {
    "MIMIC3": {
        "source_table": "PROCEDUREEVENTS_MV",
        "itemid_column": "ITEMID", "subject_id_column": "SUBJECT_ID",
        "stay_id_column": "ICUSTAY_ID", "start_column": "STARTTIME",
        "end_column": "ENDTIME", "status_column": "STATUSDESCRIPTION",
        "allowed_status": ("FinishedRunning",),
        "missing_status_allowed": False,
        "require_icu_stay_match": True,
        "require_starttime_within_icu": True,
    },
    "MIMIC4": {
        "source_table": "icu/procedureevents",
        "itemid_column": "itemid", "subject_id_column": "subject_id",
        "stay_id_column": "stay_id", "start_column": "starttime",
        "end_column": "endtime", "status_column": "statusdescription",
        "allowed_status": ("FinishedRunning",),
        "missing_status_allowed": False,
        "require_icu_stay_match": True,
        "require_starttime_within_icu": True,
    },
    "NWICU": {
        "source_table": "nw_icu/procedureevents",
        "itemid_column": "itemid", "subject_id_column": "subject_id",
        "stay_id_column": "stay_id", "start_column": "starttime",
        "end_column": "endtime", "status_column": "statusdescription",
        "allowed_status": ("FinishedRunning",),
        "missing_status_allowed": True,
        "require_icu_stay_match": True,
        "require_starttime_within_icu": True,
    },
}

# Fail closed. No source-table evidence was sufficient to retain these in the
# strict final mapping. Their presence in raw files cannot produce a label 1.
DISALLOWED_DATABASES = frozenset(DATABASE_COLUMNS) - ALLOWED_DATABASES


def _canon(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").casefold())


def _id(value: Any) -> str:
    text = str(value if value is not None else "").strip().strip('"')
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _missing(value: Any) -> bool:
    return value is None or str(value).strip().casefold() in {"", "none", "null", "nan", "nat"}


def _get(row: Mapping[str, Any], *aliases: str) -> Any:
    """Case/underscore-insensitive lookup in DictReader/parquet row objects."""
    lookup = {_canon(k): v for k, v in row.items()}
    for alias in aliases:
        key = _canon(alias)
        if key in lookup:
            return lookup[key]
    return None


def parse_time(value: Any) -> Optional[datetime]:
    """Parse source timestamps; normalized to naive UTC only when timezone is supplied.

    Follows the same convention as the project's strict Mapping audit. Source
    ICU tables ordinarily use timezone-naive, internally consistent times.
    """
    if _missing(value):
        return None
    if isinstance(value, datetime):
        result = value
    else:
        text = str(value).strip().replace("Z", "+00:00")
        try:
            result = datetime.fromisoformat(text)
        except ValueError:
            result = None
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                        "%Y-%m-%d", "%m/%d/%Y %H:%M:%S"):
                try:
                    result = datetime.strptime(text, fmt)
                    break
                except ValueError:
                    pass
            if result is None:
                return None
    if result.tzinfo is not None:
        return result.astimezone(timezone.utc).replace(tzinfo=None)
    return result


def split_source_ids(cell: Any) -> list[str]:
    """Mapping cells may have multiple IDs, separated by newlines/semicolon.

    Never split on |: some databases use | inside their source names/IDs.
    """
    if _missing(cell):
        return []
    return [part.strip() for part in re.split(r"[\r\n;]+", str(cell)) if part.strip()]


def load_mapping(path: str | Path = MAPPING_FILE) -> dict[tuple[str, str], dict[str, str]]:
    """Load / validate the exact combined Mapping_procedure.csv structure.

    Returns lookup[(DATABASE, SOURCE_ID)] = {"NAME":..., "PROCEDURE_TYPE":...}.
    Rejects ambiguous duplicate IDs, invalid types and any disallowed source.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"NAME", "PROCEDURE_TYPE", *DATABASE_COLUMNS}
        missing_columns = required - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"Mapping missing required columns: {sorted(missing_columns)}")
        lookup: dict[tuple[str, str], dict[str, str]] = {}
        all_names: set[str] = set()
        for row_num, row in enumerate(reader, 2):
            name = (row.get("NAME") or "").strip()
            procedure_type = (row.get("PROCEDURE_TYPE") or "").strip().upper()
            if not name or procedure_type not in PROCEDURE_TYPES:
                raise ValueError(f"Invalid NAME or PROCEDURE_TYPE at Mapping row {row_num}")
            if name in all_names:
                raise ValueError(f"Duplicate NAME row: {name}")
            all_names.add(name)
            for db in DATABASE_COLUMNS:
                ids = split_source_ids(row.get(db))
                if ids and db not in ALLOWED_DATABASES:
                    raise ValueError(f"Unapproved database {db} has mapped IDs: {name}")
                for sid in ids:
                    key = (db, _id(sid))
                    if key in lookup:
                        raise ValueError(f"Duplicate or conflicting SOURCE_ID: {key}")
                    if not key[1]:
                        raise ValueError(f"Empty SOURCE_ID at row {row_num}")
                    if procedure_type == "CONTINUOUS" and db not in {"MIMIC3", "MIMIC4"}:
                        raise ValueError(f"Continuous-duration source not approved: {db}, {sid}")
                    lookup[key] = {"NAME": name, "PROCEDURE_TYPE": procedure_type}
    if not lookup:
        raise ValueError("Mapping contains no eligible SOURCE_IDs")
    return lookup


def normalize_procedure_record(
    database: str,
    record: Mapping[str, Any],
    mapping: Mapping[tuple[str, str], Mapping[str, str]],
    *,
    subject_id: str | int,
    stay_id: str | int,
    icu_intime: Any,
    icu_outtime: Any,
    observation_start: Any = None,
    observation_end: Any = None,
    source_table: str | None = None,
) -> Optional[dict[str, Any]]:
    """Return one strictly validated patient-level event, otherwise ``None``.

    The record MUST come from the database's configured procedureevents table.
    Supply that table's name via ``source_table`` when extracting from multiple
    tables. Pass ICU patient/stay identifiers from the matching ICUSTAYS row.

    INTERVAL CONVENTION:
      - EVENT: valid starttime must fall inside ICU and observation window.
      - CONTINUOUS: starttime must fall inside ICU, actual endtime > starttime,
        and the interval must overlap the observation window positively.
      - Duration is window-clipped and expressed in hours, not raw minutes.
      - Nonqualifying rows (Rewritten/unknown status/invalid time, etc.) do not
        generate either a 1 or a reliable 0; return None.
    """
    if database not in ALLOWED_DATABASES:
        return None
    cfg = SOURCE_CONFIG[database]
    if source_table is not None:
        # Require same canonical table basename (path prefix is optional).
        if _canon(str(source_table).replace("\\", "/").split("/")[-1]) != _canon(
            cfg["source_table"].split("/")[-1]
        ):
            return None
    sid = _id(_get(record, cfg["itemid_column"], "item_id"))
    entry = mapping.get((database, sid))
    if entry is None:
        return None

    if _id(subject_id) != _id(_get(record, cfg["subject_id_column"])):
        return None
    if _id(stay_id) != _id(_get(record, cfg["stay_id_column"], "icustay_id")):
        return None
    if not _id(stay_id) or not _id(subject_id):
        return None

    status = _get(record, cfg["status_column"], "status")
    if _missing(status):
        if not cfg["missing_status_allowed"]:
            return None
    elif _canon(status) not in {_canon(s) for s in cfg["allowed_status"]}:
        return None

    icu_in = parse_time(icu_intime)
    icu_out = parse_time(icu_outtime)
    start = parse_time(_get(record, cfg["start_column"], "charttime"))
    if not (icu_in and icu_out and icu_in < icu_out and start):
        return None
    if not (icu_in <= start <= icu_out):
        return None

    # Both explicit window bounds, when present, must parse correctly.
    if observation_start is not None and parse_time(observation_start) is None:
        return None
    if observation_end is not None and parse_time(observation_end) is None:
        return None
    win_in = parse_time(observation_start) if observation_start is not None else icu_in
    win_out = parse_time(observation_end) if observation_end is not None else icu_out
    assert win_in is not None and win_out is not None
    window_left = max(icu_in, win_in)
    window_right = min(icu_out, win_out)
    if window_left > window_right:
        return None

    end_raw = _get(record, cfg["end_column"])
    end = parse_time(end_raw)
    typ = entry["PROCEDURE_TYPE"]
    if typ == "EVENT":
        # If an endtime is recorded, it must be valid and >= starttime.
        if not _missing(end_raw) and (end is None or end < start):
            return None
        if not (window_left <= start <= window_right):
            return None
        return {
            "NAME": entry["NAME"], "PROCEDURE_TYPE": typ,
            "DATABASE": database, "SOURCE_ID": sid,
            "subject_id": _id(subject_id), "stay_id": _id(stay_id),
            "label": 1, "starttime": start,
            "endtime": None, "duration_hours": None,
        }

    if typ != "CONTINUOUS":
        return None
    if end is None or end <= start:
        return None
    # Clip to ICU and requested observation window. Do not modify raw times.
    clipped_start = max(start, window_left)
    clipped_end = min(end, window_right)
    if clipped_end <= clipped_start:
        return None
    hours = (clipped_end - clipped_start).total_seconds() / SECONDS_PER_HOUR
    return {
        "NAME": entry["NAME"], "PROCEDURE_TYPE": typ,
        "DATABASE": database, "SOURCE_ID": sid,
        "subject_id": _id(subject_id), "stay_id": _id(stay_id),
        "label": 1, "starttime": start, "endtime": end,
        "interval_start": clipped_start, "interval_end": clipped_end,
        "duration_hours": hours,
    }


def merge_duration_intervals(intervals: list[tuple[datetime, datetime]]) -> float:
    """Union interval durations (hours) to avoid double-counting overlaps."""
    if not intervals:
        return 0.0
    intervals = sorted((start, end) for start, end in intervals if end > start)
    if not intervals:
        return 0.0
    merged: list[tuple[datetime, datetime]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return sum((end - start).total_seconds() for start, end in merged) / SECONDS_PER_HOUR


def summarize_one_stay(
    valid_records: list[Mapping[str, Any]],
    mapping: Mapping[tuple[str, str], Mapping[str, str]],
    *,
    coverage_complete: bool = False,
) -> dict[str, dict[str, Any]]:
    """Aggregate already-normalized records for ONE ICU stay only.

    Missing observation != definite negative. If ``coverage_complete=False``
    (default), unobserved labels are None. Set to True ONLY once complete
    source coverage, event filters, and observation windows are verified.

    Output {NAME: {"PROCEDURE_TYPE", "label", "duration_hours"}}.
    For EVENT, duration_hours is always None. For CONTINUOUS, duration is
    the UNION of all verified, window-clipped segments, in hours.
    """
    names = {}
    for entry in mapping.values():
        name = entry["NAME"]
        typ = entry["PROCEDURE_TYPE"]
        if name in names and names[name] != typ:
            raise ValueError("NAME mapped to more than one type: " + name)
        names[name] = typ
    present = set()
    spans: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
    keys = set()
    for item in valid_records:
        name = str(item["NAME"])
        typ = str(item["PROCEDURE_TYPE"])
        if name not in names or names[name] != typ or item.get("label") != 1:
            raise ValueError("Only validated, mapped procedure records are accepted")
        keys.add((item["DATABASE"], _id(item["subject_id"]), _id(item["stay_id"])))
        if len(keys) > 1:
            raise ValueError("Do not merge records from different ICU stays")
        present.add(name)
        if typ == "CONTINUOUS":
            spans[name].append((item["interval_start"], item["interval_end"]))
    result = {}
    for name, typ in names.items():
        occurred = name in present
        result[name] = {
            "PROCEDURE_TYPE": typ,
            "label": 1 if occurred else (0 if coverage_complete else None),
            "duration_hours": (
                merge_duration_intervals(spans[name]) if occurred else
                (0.0 if coverage_complete else None)
            ) if typ == "CONTINUOUS" else None,
        }
    return result


def check_mapping(path: str | Path = MAPPING_FILE) -> dict[str, Any]:
    mapping = load_mapping(path)
    by_type = defaultdict(int)
    by_database = defaultdict(int)
    names_by_type = defaultdict(set)
    for (db, _), entry in mapping.items():
        by_type[entry["PROCEDURE_TYPE"]] += 1
        by_database[db] += 1
        names_by_type[entry["PROCEDURE_TYPE"]].add(entry["NAME"])
    return {
        "mapping_path": str(Path(path).resolve()),
        "total_names": len(set(e["NAME"] for e in mapping.values())),
        "total_source_ids": len(mapping),
        "names_by_type": {k: len(v) for k, v in names_by_type.items()},
        "ids_by_type": dict(by_type),
        "ids_by_database": dict(by_database),
        "duration_unit": DURATION_UNIT,
    }


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description="Validate PRISM Procedure Config against combined Mapping")
    parser.add_argument("--mapping", type=Path, default=MAPPING_FILE)
    args = parser.parse_args()
    print(json.dumps(check_mapping(args.mapping), indent=2, ensure_ascii=False))
