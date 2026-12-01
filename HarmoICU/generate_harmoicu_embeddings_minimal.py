#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HarmoICU: frozen medical semantic embeddings + concise quality report.

Reads ONLY: HarmoICU/dataset/INPUT/event_types.csv
Writes ONLY: HarmoICU/dataset/type_embeddings/ (5 files)
Does not read prescriptions, task labels, Stage1, or patient data.

Usage:
  pip install numpy sentence-transformers
  python generate_harmoicu_embeddings_minimal.py --dry-run
  python generate_harmoicu_embeddings_minimal.py
  python generate_harmoicu_embeddings_minimal.py --overwrite
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CATEGORY_NAMES = (
    "Clinical observations and physiological measurements",
    "Medication administration and pharmacological treatment",
    "Clinical procedures and therapeutic interventions",
)
KIND_TO_CATEGORY = {"OBS": 0, "MED": 1, "PROC": 2, "CONT": 2}
EXPECTED_COUNTS = {"OBS": 107, "MED": 97, "PROC": 16, "CONT": 6}

# Small, illustrative semantic checks, NOT ground-truth accuracy benchmarks.
RELATED_PAIRS = (
    (("OBS", "Systolic Blood Pressure"), ("OBS", "Diastolic Blood Pressure")),
    (("OBS", "Creatinine"), ("OBS", "Blood Urea Nitrogen")),
    (("MED", "Insulin Regular Human"), ("MED", "Insulin Lispro")),
    (("MED", "Ceftriaxone"), ("MED", "Cefepime")),
    (("PROC", "Endotracheal Intubation"), ("PROC", "Tracheostomy Creation")),
    (("CONT", "Continuous Renal Replacement Therapy"), ("CONT", "Hemodialysis Treatment")),
)
EXAMPLES = (
    ("OBS", "Creatinine"),
    ("OBS", "Heart Rate"),
    ("MED", "Heparin"),
    ("MED", "Ceftriaxone"),
    ("PROC", "Endotracheal Intubation"),
    ("PROC", "Tracheostomy Creation"),
    ("CONT", "Invasive Mechanical Ventilation"),
    ("CONT", "Continuous Renal Replacement Therapy"),
)


@dataclass(frozen=True)
class EventType:
    event_id: int
    kind: str
    name: str
    unit: str


def load_types(csv_path: Path) -> list[EventType]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Empty event_types.csv")
        header = {x.strip().upper(): x for x in reader.fieldnames}
        required = {"EVENT_ID", "TYPE", "NAME"}
        if not required.issubset(header):
            raise ValueError(f"Expected columns {required}; got {reader.fieldnames}")
        rows = []
        for line, r in enumerate(reader, 2):
            if not any((x or "").strip() for x in r.values()):
                continue
            kind = (r[header["TYPE"]] or "").strip().upper()
            if kind not in KIND_TO_CATEGORY:
                raise ValueError(f"line {line}: unexpected TYPE={kind!r}")
            name = (r[header["NAME"]] or "").strip()
            if not name:
                raise ValueError(f"line {line}: empty NAME")
            try:
                eid = int((r[header["EVENT_ID"]] or "").strip())
            except ValueError as e:
                raise ValueError(f"line {line}: invalid EVENT_ID") from e
            unit = (r.get(header.get("UNIT", "")) or "").strip()
            rows.append(EventType(eid, kind, name, unit))

    if not rows:
        raise ValueError("event_types.csv has no rows")
    if len({r.event_id for r in rows}) != len(rows):
        raise ValueError("Duplicate EVENT_ID. Refusing to make ambiguous embedding index.")
    if len({(r.kind, r.name) for r in rows}) != len(rows):
        raise ValueError("Duplicate (TYPE, NAME). Please check event_types.csv.")
    return sorted(rows, key=lambda r: r.event_id)


def encoding_text(r: EventType) -> str:
    category = CATEGORY_NAMES[KIND_TO_CATEGORY[r.kind]]
    if r.kind == "OBS":
        if r.name.casefold() == "vancomycin":
            # Same string occurs as a MED; here it is a blood concentration measurement.
            return f"{category}: vancomycin blood drug concentration measurement."
        return f"{category}: {r.name}."
    if r.kind == "MED":
        return f"{category}: administration of {r.name}."
    if r.kind == "PROC":
        return f"{category}: discrete procedure event, {r.name}."
    return f"{category}: continuous treatment with recorded duration, {r.name}."


def normalize(arr: np.ndarray, expected_rows: int, label: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != expected_rows or arr.shape[1] < 2:
        raise ValueError(f"{label}: bad embedding matrix shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{label}: contains non-finite values")
    norms = np.linalg.norm(arr, axis=1)
    if np.any(norms < 1e-10):
        raise ValueError(f"{label}: contains a zero vector")
    return arr / norms[:, None]


def concise_report(rows: list[EventType], vec: np.ndarray, cat_vec: np.ndarray,
                   model_name: str) -> str:
    lookup = {(r.kind, r.name): i for i, r in enumerate(rows)}
    sim = vec @ vec.T
    n = len(rows)
    offdiag = sim[np.triu_indices(n, k=1)]
    counts = Counter(r.kind for r in rows)
    text = [
        "HarmoICU 固定医学语义 Embedding — 简要评估报告",
        "=" * 63,
        f"Encoder: {model_name} (预训练模型直接推理，未微调)",
        "输入：dataset/INPUT/event_types.csv；仅 OBS/MED/PROC/CONT；不读取处方 Label",
        f"Type: {n} (OBS={counts['OBS']}, MED={counts['MED']}, PROC={counts['PROC']}, CONT={counts['CONT']})",
        f"Category: 3；Embedding 维度: {vec.shape[1]}；均为 L2-normalized float32",
        "Category IDs: 0=Clinical observations; 1=Medication administration; 2=Clinical interventions",
        "",
        "[1] 基本检查",
        f"NaN/Inf/零向量：无（已验证）；不同事件向量 cosine P5/P50/P95="
        + "/".join(f"{x:.3f}" for x in np.percentile(offdiag, [5, 50, 95])),
        f"不同事件对 cosine >= 0.99: {int(np.sum(offdiag >= 0.99))}（仅作人工核查提示）",
        "",
        "[2] 代表性相关医学概念对 — Cosine (相关不代表等价)",
    ]
    for a, b in RELATED_PAIRS:
        if a in lookup and b in lookup:
            s = float(sim[lookup[a], lookup[b]])
            text.append(f"{a[0]} {a[1]}  /  {b[0]} {b[1]}: {s:.3f}")
        else:
            text.append(f"未找到：{a} / {b}")

    v1 = ("OBS", "Vancomycin")
    v2 = ("MED", "Vancomycin")
    text += ["", "[3] 同名不同含义检查"]
    if v1 in lookup and v2 in lookup:
        text.append(f"Vancomycin (OBS 浓度测量 vs MED 实际给药): cosine={sim[lookup[v1],lookup[v2]]:.3f}")
        text.append("两者分别编码、分别保留 EVENT_ID；不能把该 cosine 直接当作正确率。")
    else:
        text.append("当前 event_types.csv 未同时包含 OBS/MED Vancomycin。")

    text += ["", "[4] 各种事件的示例最近邻（全局 Top-2）"]
    for event in EXAMPLES:
        if event not in lookup:
            continue
        i = lookup[event]
        order = np.argsort(-sim[i])
        top = [int(j) for j in order if int(j) != i][:2]
        neighbors = "; ".join(f"{rows[j].kind}:{rows[j].name} ({sim[i,j]:.3f})" for j in top)
        text.append(f"{event[0]}:{event[1]} => {neighbors}")

    text += [
        "", "[说明]",
        "以上仅检查数值有效性和少量语义邻域，不能判定医学语义准确率。",
        "Category-aware prompt 可能强化同类别聚集；正式有效性需通过下游消融验证。",
        "向量顺序由 type_embedding_index.csv 的 ROW_INDEX 决定，不能直接把 EVENT_ID 当行号。",
    ]
    return "\n".join(text) + "\n"


def write_csv(path: Path, fields: list[str], entries: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(entries)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate frozen type/category embeddings inside HarmoICU/dataset")
    parser.add_argument("--dataset", type=Path, default=root / "dataset",
                        help="Folder containing INPUT/event_types.csv")
    parser.add_argument("--model", default="FremyCompany/BioLORD-2023")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None, help="cpu or cuda; default: auto")
    parser.add_argument("--dry-run", action="store_true", help="Only validate names and prompts, without model download")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing 5 generated files")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    src = args.dataset / "INPUT" / "event_types.csv"
    rows = load_types(src)
    counts = Counter(r.kind for r in rows)
    print("[EVENT TYPES]", len(rows), dict(counts))
    if dict(counts) != EXPECTED_COUNTS:
        print("[NOTICE] Counts differ from audited 2026-11-12 list:", EXPECTED_COUNTS)
    prompts = [encoding_text(r) for r in rows]
    if args.dry_run:
        print("[OK] INPUT verified; examples:")
        for r, prompt in list(zip(rows, prompts))[:4]:
            print(" ", r.event_id, r.kind, "=>", prompt)
        return

    out = args.dataset / "type_embeddings"
    files = ["type_embeddings.npy", "category_embeddings.npy", "type_embedding_index.csv",
             "category_embedding_index.csv", "report.txt"]
    existing = [f for f in files if (out / f).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Already exists in {out}: {existing}. Add --overwrite to replace.")

    from sentence_transformers import SentenceTransformer
    print("[ENCODER]", args.model)
    encoder = SentenceTransformer(args.model, device=args.device) if args.device else SentenceTransformer(args.model)
    encoder.eval()
    raw = encoder.encode(prompts + list(CATEGORY_NAMES), batch_size=args.batch_size,
                         convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
    raw = normalize(raw, len(rows) + 3, "all embeddings")
    vec, cat_vec = raw[:len(rows)], raw[len(rows):]
    report = concise_report(rows, vec, cat_vec, args.model)

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "type_embeddings.npy", vec)
    np.save(out / "category_embeddings.npy", cat_vec)
    write_csv(out / "type_embedding_index.csv",
              ["ROW_INDEX", "EVENT_ID", "TYPE", "NAME", "UNIT", "CATEGORY_ID", "ENCODING_TEXT"],
              [{"ROW_INDEX": i, "EVENT_ID": r.event_id, "TYPE": r.kind,
                "NAME": r.name, "UNIT": r.unit,
                "CATEGORY_ID": KIND_TO_CATEGORY[r.kind], "ENCODING_TEXT": prompts[i]}
               for i, r in enumerate(rows)])
    write_csv(out / "category_embedding_index.csv", ["CATEGORY_ID", "CATEGORY_NAME"],
              [{"CATEGORY_ID": i, "CATEGORY_NAME": name} for i, name in enumerate(CATEGORY_NAMES)])
    (out / "report.txt").write_text(report, encoding="utf-8")

    print("[SAVED]", out.resolve())
    print("  type_embeddings.npy:", vec.shape, "category_embeddings.npy:", cat_vec.shape)
    print("  report.txt: concise quality audit")


if __name__ == "__main__":
    main()
