#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Package the completed HarmoICU Stage2 benchmark as a self-contained dataset.

Run from HarmoICU/ after build_stage2_all_labels.py has completed:
    python build_stage2_dataset.py

Reads:
    Stage2data/INPUT/{static.parquet,event_types.csv,manifest.json,events/part-*.parquet}
    Stage2data/LABEL/ eight task label CSVs
    Stage2data/train_test.csv

Writes a NEW HarmoICU/dataset/ directory. Does not alter Stage1/Stage2 inputs,
labels, mappings, IDs, or TRAIN/TEST assignments. Retains ONLY SAMPLE_IDs actually
used by >=1 of the eight task groups. Source IDs stay unchanged and can be sparse.
Output is deliberately minimal: dataset/INPUT/, dataset/LABEL/ (exactly eight
label CSVs), dataset/train_test.csv, and dataset/README_CN.txt. No mapping/
folder, task_index, root manifest, or audit reports are copied. INPUT retains
its essential event_types.csv and manifest.json reader metadata.
The standalone dataset's INPUT contains only [0,48)h, so no future target events
are accidentally delivered to the model. An unfinished CONT duration is hidden
by excluding that event (the same conservative policy as the previous reader).
C1 result masking is performed by the MODEL DATALOADER, not by this packager.

IMPORTANT: D2 labels are prescribed orders from Stage1 used *when those labels
were originally constructed*. The dataset itself does NOT need Stage1 to train.
The medication negative-capture caveat and stay-level split limitation remain.

Requires: numpy, pandas, pyarrow.parquet (NOT pyarrow.dataset), tqdm.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

TASKS = {
    'mortality': 'mortality.csv',
    'los_6class': 'los_6class.csv',
    'phenotyping': 'phenotyping.csv',
    'icu_readmission_5class': 'icu_readmission_5class.csv',
    'observation_imputation': 'observation_imputation.csv',
    'observation_forecasting': 'observation_forecasting.csv',
    'procedure_after48': 'procedure_after48.csv',
    'medication_after48': 'medication_after48.csv',
}
TARGET_TASKS = {'observation_imputation', 'observation_forecasting'}
CUTOFF = 48.0
END = 168.0


def fail(msg):
    raise RuntimeError(msg)


def parquet_api():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        return pa, pq
    except (ImportError, OSError) as exc:
        raise RuntimeError('pyarrow.parquet unavailable (possibly a blocked Windows DLL): ' + str(exc)) from exc


def safe_json(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'Not JSON serializable: {type(obj).__name__}')


def write_json(obj, file):
    file.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=safe_json), encoding='utf-8')


def registry_table(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    reg = pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    must = {'SAMPLE_ID', 'SOURCE_DB', 'SOURCE_STAY', 'PARTITION', 'EVENT_SHARD'}
    if not must.issubset(reg.columns):
        fail(f'{path}: registry missing {sorted(must - set(reg.columns))}')
    reg['SAMPLE_ID'] = pd.to_numeric(reg.SAMPLE_ID, errors='raise').astype('int64')
    if reg.SAMPLE_ID.isna().any() or reg.SAMPLE_ID.le(0).any() or reg.SAMPLE_ID.duplicated().any():
        fail('train_test.csv has invalid/duplicated SAMPLE_ID')
    if reg.duplicated(['SOURCE_DB', 'SOURCE_STAY']).any():
        fail('train_test.csv duplicated SOURCE_DB / SOURCE_STAY')
    splits = reg.PARTITION.str.upper().str.strip()
    if not splits.isin(['TRAIN', 'TEST']).all():
        fail('train_test.csv PARTITION must be TRAIN or TEST')
    reg.sort_values('SAMPLE_ID', inplace=True, kind='mergesort')
    reg.reset_index(drop=True, inplace=True)
    return reg


def validate_and_index_labels(root, reg, chunk_rows=200_000):
    """Streaming label validation, keep membership bitmasks without loading huge C1/C2 CSVs."""
    nmax = int(reg.SAMPLE_ID.max())
    permitted = np.zeros(nmax+1, dtype=bool)
    permitted[reg.SAMPLE_ID.to_numpy()] = True
    expected_split = np.zeros(nmax+1, dtype=np.uint8)
    expected_split[reg.SAMPLE_ID.to_numpy()] = np.where(reg.PARTITION.str.upper()=='TRAIN', 1, 2)
    db_values = sorted(reg.SOURCE_DB.unique())
    db_index = {name: i+1 for i, name in enumerate(db_values)}
    expected_db = np.zeros(nmax+1, dtype=np.uint8)
    expected_db[reg.SAMPLE_ID.to_numpy()] = reg.SOURCE_DB.map(db_index).to_numpy(dtype=np.uint8)
    task_masks = {k: np.zeros(nmax+1, dtype=bool) for k in TASKS}
    task_counts = {}
    for task, filename in TASKS.items():
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(f'Missing mandatory Label: {path}. Run build_stage2_all_labels.py first.')
        is_target = task in TARGET_TASKS
        seen = np.zeros(nmax+1, dtype=np.uint8)
        target_counts = np.zeros(nmax+1, dtype=np.uint8) if is_target else None
        target_bits = np.zeros(nmax+1, dtype=np.uint16) if is_target else None
        row_total = 0
        for frame in pd.read_csv(path, encoding='utf-8-sig', chunksize=chunk_rows,
                                 dtype={'SAMPLE_ID': 'int64', 'SPLIT':'string', 'SOURCE_DB':'string'},
                                 low_memory=False):
            if not {'SAMPLE_ID','SPLIT','SOURCE_DB'}.issubset(frame.columns):
                fail(f'{path}: missing SAMPLE_ID / SPLIT / SOURCE_DB')
            ids = frame.SAMPLE_ID.to_numpy(dtype='int64')
            if len(ids)==0:
                continue
            if ids.min()<=0 or ids.max()>nmax or not permitted[ids].all():
                fail(f'{path}: Label contains SAMPLE_ID absent from Stage2 train_test.csv')
            sp = frame.SPLIT.str.upper().str.strip().map({'TRAIN':1,'TEST':2})
            if sp.isna().any() or not np.array_equal(sp.to_numpy(dtype=np.uint8), expected_split[ids]):
                fail(f'{path}: label SPLIT conflicts with original Stage2 registry')
            db_ids = frame.SOURCE_DB.map(db_index)
            if db_ids.isna().any() or not np.array_equal(db_ids.to_numpy(dtype=np.uint8), expected_db[ids]):
                fail(f'{path}: label SOURCE_DB conflicts with original Stage2 registry')
            if is_target:
                required = {'TARGET_INDEX','HOURS','EVENT_ID','TARGET_VALUE'}
                if not required.issubset(frame.columns):
                    fail(f'{path}: missing target fields {required-set(frame.columns)}')
                idx = pd.to_numeric(frame.TARGET_INDEX, errors='coerce').to_numpy()
                h = pd.to_numeric(frame.HOURS, errors='coerce').to_numpy(dtype=np.float64)
                ev = pd.to_numeric(frame.EVENT_ID, errors='coerce').to_numpy(dtype=np.float64)
                val = pd.to_numeric(frame.TARGET_VALUE, errors='coerce').to_numpy(dtype=np.float64)
                good_hour = (h>=0)&(h<48) if task=='observation_imputation' else (h>=48)&(h<168)
                if (not np.isfinite(idx).all() or not ((idx>=0)&(idx<=9)&(idx==np.floor(idx))).all()
                    or not np.isfinite(h).all() or not good_hour.all()
                    or not np.isfinite(ev).all() or not np.isfinite(val).all()):
                    fail(f'{path}: invalid target index/time/event/result')
                ids_unique, counts = np.unique(ids, return_counts=True)
                if (target_counts[ids_unique].astype(np.uint32) + counts > 10).any():
                    fail(f'{path}: some stay has more than 10 target rows')
                np.add.at(target_counts, ids, 1)
                np.bitwise_or.at(target_bits, ids, (1 << idx.astype(np.uint16)))
                task_masks[task][ids_unique] = True
            else:
                if len(np.unique(ids))!=len(ids) or seen[ids].any():
                    fail(f'{path}: duplicate SAMPLE_ID in stay-level label')
                seen[ids] = 1
                # Verify each included stay has >=1 real label (not all missing).
                label_cols=[c for c in frame.columns if c not in ('SAMPLE_ID','SPLIT','SOURCE_DB')]
                if not label_cols:
                    fail(f'{path}: no task label columns')
                if not frame[label_cols].notna().any(axis=1).all():
                    fail(f'{path}: included stay with all task values UNKNOWN')
                task_masks[task][ids] = True
            row_total += len(frame)
        ids_selected = np.flatnonzero(task_masks[task])
        if not len(ids_selected):
            fail(f'{path}: no usable sample IDs')
        if is_target and not (target_counts[ids_selected]==10).all():
            fail(f'{path}: not exactly ten target rows per selected stay')
        if is_target and not (target_bits[ids_selected]==1023).all():
            fail(f'{path}: TARGET_INDEX not exactly 0..9 per selected stay')
        task_counts[task] = {'stays': int(len(ids_selected)), 'rows': int(row_total),
                             'train_stays': int((expected_split[ids_selected]==1).sum()),
                             'test_stays': int((expected_split[ids_selected]==2).sum())}
        print(f'[LABEL] {task:27s} {len(ids_selected):,} stays / {row_total:,} rows', flush=True)
    union = np.zeros(nmax+1, dtype=bool)
    for a in task_masks.values():
        union |= a
    return union, task_masks, task_counts


def copy_task_labels(label_root, staging):
    """Copy the 8 final task labels byte-for-byte; no extra audit/mapping files."""
    for filename in TASKS.values():
        shutil.copy2(label_root / filename, staging / 'LABEL' / filename)


def write_static(pq, pa, original, dest, selected, batch_rows):
    pf=pq.ParquetFile(str(original))
    if 'SAMPLE_ID' not in pf.schema_arrow.names:
        fail(f'{original}: no SAMPLE_ID field')
    w=None
    nmax=len(selected)-1
    seen=np.zeros(nmax+1,dtype=np.uint8)
    written=0
    try:
        for batch in pf.iter_batches(batch_size=batch_rows, use_threads=True):
            table=pa.Table.from_batches([batch])
            ids=table['SAMPLE_ID'].to_numpy(zero_copy_only=False).astype(np.int64)
            if len(ids) and (ids.min()<1 or ids.max()>nmax):
                fail(f'{original}: bad SAMPLE_ID in static.parquet')
            mask=selected[ids]
            if not mask.any():
                continue
            ids_kept=ids[mask]
            if seen[ids_kept].any() or len(np.unique(ids_kept))!=len(ids_kept):
                fail('Duplicate SAMPLE_ID in Stage2 static.parquet')
            seen[ids_kept]=1
            table=table.filter(pa.array(mask))
            if w is None:
                w=pq.ParquetWriter(str(dest),pf.schema_arrow,compression='zstd',write_statistics=True)
            w.write_table(table,row_group_size=65536)
            written+=len(ids_kept)
    finally:
        if w is not None:
            w.close()
    expected=int(selected.sum())
    if written != expected:
        missing=np.flatnonzero(selected & ~seen.astype(bool))
        fail(f'Static rows {written:,} != selected {expected:,}; e.g. missing SAMPLE_ID={missing[:10].tolist()}')
    return written


def write_events(pq,pa,source_root,dest_root,selected,cont_ids,batch_rows,zstd_level):
    parts=sorted((source_root/'events').glob('part-*.parquet'))
    if not parts:
        fail(f'No Stage2 INPUT events/part-*.parquet files at {source_root}')
    nmax=len(selected)-1
    # Use O(1) boolean array lookup for very large event streams.
    max_event = max(cont_ids) if cont_ids else 0
    cont_mask=np.zeros(max_event+1,dtype=bool)
    if cont_ids:
        cont_mask[np.array(sorted(cont_ids),dtype=np.int64)] = True
    counts=np.zeros(nmax+1,dtype=np.int64)
    total_events=0
    output_shards=0
    dropped_future=0
    dropped_unfinished=0
    for part in tqdm(parts,desc='Pack Stage2 INPUT into 0-48h',unit='shard'):
        pf=pq.ParquetFile(str(part))
        need={'SAMPLE_ID','HOURS','EVENT_ID','VALUE'}
        if not need.issubset(pf.schema_arrow.names):
            fail(f'{part}: missing event columns {sorted(need-set(pf.schema_arrow.names))}')
        writer=None
        try:
            for rb in pf.iter_batches(batch_size=batch_rows, use_threads=True):
                table=pa.Table.from_batches([rb])
                sid=table['SAMPLE_ID'].to_numpy(zero_copy_only=False).astype(np.int64)
                hours=table['HOURS'].to_numpy(zero_copy_only=False).astype(np.float64)
                event=table['EVENT_ID'].to_numpy(zero_copy_only=False).astype(np.int64)
                values=table['VALUE'].to_numpy(zero_copy_only=False).astype(np.float64)
                if not len(sid):
                    continue
                if sid.min()<1 or sid.max()>nmax:
                    fail(f'{part}: event SAMPLE_ID outside original registry')
                if not np.isfinite(hours).all() or not ((hours>=0)&(hours<END)).all():
                    fail(f'{part}: Stage2 event HOURS outside [0,168h)')
                keep=selected[sid]&(hours<CUTOFF)
                dropped_future+=int((selected[sid]&(hours>=CUTOFF)).sum())
                if keep.any() and len(cont_mask):
                    k=np.flatnonzero(keep)
                    is_cont=(event[k] < len(cont_mask)) & cont_mask[np.minimum(event[k],len(cont_mask)-1)]
                    unfinished=is_cont & (~np.isfinite(values[k]) | (hours[k]+values[k]>CUTOFF))
                    if unfinished.any():
                        keep[k[unfinished]]=False
                        dropped_unfinished+=int(unfinished.sum())
                if not keep.any():
                    continue
                kept_ids=sid[keep]
                unique, number=np.unique(kept_ids,return_counts=True)
                counts[unique]+=number
                filtered=table.filter(pa.array(keep))
                if writer is None:
                    writer=pq.ParquetWriter(str(dest_root/part.name),pf.schema_arrow,
                                            compression='zstd',compression_level=zstd_level,
                                            write_statistics=True,use_dictionary=['EVENT_ID'])
                    output_shards+=1
                writer.write_table(filtered,row_group_size=65536)
                total_events+=len(kept_ids)
        finally:
            if writer is not None:
                writer.close()
    missing=np.flatnonzero(selected & (counts==0))
    if len(missing):
        fail(f'{len(missing):,} selected Sample IDs have no readable [0,48h) event after clipping; '
             f'first IDs={missing[:12].tolist()}; check data and CONT policy')
    return {'num_events':int(total_events),'event_shards':output_shards,
            'future_event_rows_excluded':dropped_future,
            'unfinished_continuous_rows_excluded':dropped_unfinished,
            'selected_stays_verified_nonempty':int((counts>0).sum())}



def main():
    p=argparse.ArgumentParser(description='Build independent HarmoICU/dataset/ with 0-48h INPUT, all eight LABEL groups and original split mapping')
    p.add_argument('--stage2-root',type=Path,default=Path('Stage2data'))
    p.add_argument('--out',type=Path,default=Path('dataset'))
    p.add_argument('--batch-rows',type=int,default=100_000)
    p.add_argument('--zstd-level',type=int,default=3)
    p.add_argument('--overwrite',action='store_true',help='Replace existing dataset/ only after new package validates successfully')
    args=p.parse_args()
    if args.batch_rows<1000:
        p.error('--batch-rows must be >=1000')
    if not 1<=args.zstd_level<=15:
        p.error('--zstd-level must be 1..15')
    stage2=args.stage2_root
    input_root=stage2/'INPUT'
    labels=stage2/'LABEL'
    registry=stage2/'train_test.csv'
    out=args.out
    for f in (input_root/'static.parquet',input_root/'manifest.json',input_root/'event_types.csv',registry):
        if not f.is_file():
            raise FileNotFoundError(f)
    if not labels.is_dir():
        fail(f'No finished Stage2 labels directory at {labels}; build all labels first')
    if out.exists() and not args.overwrite:
        fail(f'{out} already exists. Keep it unchanged or explicitly pass --overwrite.')
    staging=out.parent/f'.{out.name}_building'
    if staging.exists():
        fail(f'Unfinished staging directory exists: {staging}; inspect/remove it first')
    pa,pq=parquet_api()
    reg=registry_table(registry)
    source_manifest=json.loads((input_root/'manifest.json').read_text(encoding='utf-8'))
    if int(source_manifest.get('num_samples',-1))!=len(reg):
        fail('Stage2 INPUT manifest.num_samples differs from train_test.csv')
    print('[1/5] Validate all eight task Label files and original TRAIN/TEST',flush=True)
    selected,task_masks,task_stats=validate_and_index_labels(labels,reg,args.batch_rows)
    formal=reg.loc[selected[reg.SAMPLE_ID.to_numpy(dtype=np.int64)]].copy()
    if formal.empty:
        fail('No task-eligible samples to package')
    print(f'[SELECTED] {len(formal):,} / {len(reg):,} source samples used by >=1 task',flush=True)
    # Retain IDs and registry EVENT_SHARD links unchanged (no renumbering).
    expected_parts=set('INPUT/events/'+p.name for p in (input_root/'events').glob('part-*.parquet'))
    if not set(formal.EVENT_SHARD).issubset(expected_parts):
        fail('Some selected registry EVENT_SHARD paths are missing from original Stage2 INPUT')
    staging.mkdir(parents=True,exist_ok=False)
    (staging/'INPUT'/'events').mkdir(parents=True)
    (staging/'LABEL').mkdir()
    try:
        print('[2/5] Copy exactly 8 final task Label CSVs and event dictionary',flush=True)
        copy_task_labels(labels,staging)
        shutil.copy2(input_root/'event_types.csv',staging/'INPUT'/'event_types.csv')
        formal.to_csv(staging/'train_test.csv',encoding='utf-8-sig',index=False)
        print('[3/5] Filter original Stage2 static.parquet',flush=True)
        static_rows=write_static(pq,pa,input_root/'static.parquet',staging/'INPUT'/'static.parquet',selected,args.batch_rows)
        types=pd.read_csv(input_root/'event_types.csv',encoding='utf-8-sig')
        if not {'EVENT_ID','TYPE'}.issubset(types.columns):
            fail('Stage2 event_types.csv lacks EVENT_ID/TYPE')
        if types.EVENT_ID.duplicated().any():
            fail('Duplicate EVENT_ID in event_types.csv')
        cont_ids=set(pd.to_numeric(types.loc[types.TYPE.astype(str).str.upper().eq('CONT'),'EVENT_ID'],errors='raise').astype(int))
        print('[4/5] Compress and write selected Stage2 events in [0,48h)',flush=True)
        event_stat=write_events(pq,pa,input_root,staging/'INPUT'/'events',selected,cont_ids,args.batch_rows,args.zstd_level)
        train=int(formal.PARTITION.str.upper().eq('TRAIN').sum()); test=len(formal)-train
        original_manifest_copy={k:source_manifest[k] for k in ('primary_buckets','secondary_buckets','shard_formula','unit_policy_sha256') if k in source_manifest}
        in_manifest={
            'version':'final-benchmark-v1','format':'compressed_parquet_zstd_dictionary',
            'num_samples':len(formal),'max_sample_id':int(reg.SAMPLE_ID.max()),
            'sparse_sample_ids':True,'num_events':event_stat['num_events'],
            'schema_events':source_manifest.get('schema_events',{}),
            'window':'0<=HOURS<48','event_dictionary':'event_types.csv',
            'static':'static.parquet','shard_directory':'events',
            'continuous_temporal_warning':'Unfinished CONT rows at 48h have been omitted from this final Input; never expose their final duration before it is known.',
            'model_input':'All task groups read [0,48h) only. C1 must dynamically mask all matching (SAMPLE_ID,HOURS,EVENT_ID) Observation rows.',
            **original_manifest_copy,
        }
        write_json(in_manifest,staging/'INPUT'/'manifest.json')
        print('[5/5] Write dataset README and commit',flush=True)
        # All human-readable task semantics live in this README. The only JSON
        # retained is INPUT/manifest.json, required by the compressed INPUT format.
        readme = f"""HarmoICU Stage2 正式八任务数据集
========================================

一、目录结构（不复制 mapping、不保留审计 CSV/JSON）
------------------------------------------------
dataset/
  INPUT/
    static.parquet
    event_types.csv
    manifest.json
    events/part-*.parquet
  LABEL/
    mortality.csv
    los_6class.csv
    phenotyping.csv
    icu_readmission_5class.csv
    observation_imputation.csv
    observation_forecasting.csv
    procedure_after48.csv
    medication_after48.csv
  train_test.csv
  README_CN.txt

二、数据来源与样本规模
--------------------
来自 Stage2data/INPUT、Stage2data/LABEL、Stage2data/train_test.csv；源文件完全不修改。
原始注册：{len(reg):,} 个 ICU Stay。
正式样本：{len(formal):,} 个（至少参与一个任务）；TRAIN={train:,}，TEST={test:,}。
实际存储的模型输入动态事件：{event_stat['num_events']:,} 条。
事件分片：{event_stat['event_shards']:,} 个。
原样保留 SAMPLE_ID（可能不连续），不重新划分 Train/Test；通过 train_test.csv 查找有效 ID。
INPUT/event_types.csv 是解码 EVENT_ID 必需的统一事件字典，不是药物 ATC 映射。
INPUT/manifest.json 是压缩事件的读取元信息；不另外生成 dataset/manifest.json。

三、INPUT 的时间定义
------------------
所有八个任务的模型输入统一为 0 <= HOURS < 48，Static + 该时间窗内可用动态事件。
原 Stage2 数据中的 [48,168) 事件只参与 Label 生成，不会包含在此数据包的 INPUT。
来自所选 Stay、被截掉的 [48,168) 未来事件行：{event_stat['future_event_rows_excluded']:,}。
最终时长在第48小时尚未完全可知的 CONT 事件，打包时保守排除：{event_stat['unfinished_continuous_rows_excluded']:,} 行；不泄漏未来最终时长。

四、八任务 Label（全部由 Stage2data/LABEL 原样复制）
-----------------------------------------------
A1 mortality.csv：Stage1 原48h Landmark 院内死亡二分类。
A2 los_6class.csv：ICU 停留 >48h 且存活出 ICU；48h 后剩余 ICU 时间六分类（不含 SICDB）。
A3 phenotyping.csv：42 个疾病独立二分类。
A4 icu_readmission_5class.csv：保守随访定义的五分类 ICU 再入科标签。
C1 observation_imputation.csv：前48h内 10 个 OBS 数值目标，包含 SAMPLE_ID、HOURS、EVENT_ID、TARGET_VALUE 等。DataLoader 必须隐藏这些目标的 VALUE，而不是修改原始 INPUT。
C2 observation_forecasting.csv：未来 [48,168) 中 10 个 OBS 数值目标；未来事件不在 INPUT 中。
D1 procedure_after48.csv：ICU >72h，预测 [48,168) 五类未来离散 Procedure（二分类多标签），不含 Continuous Treatment。
D2 medication_after48.csv：ICU >72h，预测 [48,168) 实际新开立过的 ATC3 药物类别（二分类多标签）；这是处方 Label，不是 Input 中 MED 给药事件的直接转换。

各任务正式样本数量（只统计合法 Stay，不将 C1/C2 的10条误算为10人）：
"""
        for task, stats in task_stats.items():
            readme += (f"  {task}: {stats['stays']:,} stays（TRAIN={stats['train_stays']:,}, "
                       f"TEST={stats['test_stays']:,}），标签记录 {stats['rows']:,} 行\n")
        readme += """
五、DataLoader 使用限制
--------------------
1. 以 dataset/train_test.csv 读取 SAMPLE_ID、SOURCE_DB、SOURCE_STAY、PARTITION 和 EVENT_SHARD。
2. 根据 EVENT_SHARD 加载该分片，再用 SAMPLE_ID 过滤；INPUT 的 SAMPLE_ID 可能稀疏。
3. C1：对每个 Target 通过 SAMPLE_ID + HOURS + EVENT_ID 定位；同键重复的 OBS 必须全部遮蔽，避免答案泄漏。原始 TARGET_VALUE 只能用作训练监督或评测。
4. C2：预测时可使用目标 Type/Time，但不允许把目标 Result 或 [48,168) 的其他真实事件输入编码器。
5. D1/D2：标签中的空值应保留为 Unknown，不可直接转换为阴性。
6. 现有划分是 Stay 级随机划分，不保证患者级 Train/Test 完全隔离。
7. 药物 ATC3 人工映射、未来药物与 Procedure 阴性来源覆盖仍有待医学/数据质量审查。
8. 这是训练/评估的数据包，不包含原始 Stage1 或构建 Label 所需的外部处方/结局证据；重新生成 Label 仍需上游数据。

六、文件精简说明
---------------
不含 mapping/ 目录、task_index.csv、数据集根目录 manifest.json、Label 审计报告，亦不附加额外的统计表。
只保留模型读取不可缺少的 INPUT（含事件字典与读取 manifest）、八个正式 Label、Train/Test 和本 README。
"""
        (staging/'README_CN.txt').write_text(readme, encoding='utf-8')
        if out.exists():
            # No partial overwrite: move old dataset aside, commit staging, then delete backup.
            backup=out.parent/f'.{out.name}_old_backup'
            if backup.exists():
                fail(f'Backup directory exists: {backup}; cannot safely overwrite')
            out.rename(backup)
            try:
                staging.rename(out)
            except Exception:
                if not out.exists():
                    backup.rename(out)
                raise
            shutil.rmtree(backup)
        else:
            staging.rename(out)
        print('\n=== DATASET READY ===',flush=True)
        print(f'  Directory: {out.resolve()}')
        print(f'  Formal Samples: {len(formal):,}  TRAIN={train:,}  TEST={test:,}')
        print(f'  Static rows: {static_rows:,}; input event rows [0,48h): {event_stat["num_events"]:,}')
        print(f'  Source Stage2 INPUT/LABEL were not modified.')
    except Exception:
        print(f'[ERROR] Packaging failed. Inspect temporary directory: {staging}',file=sys.stderr,flush=True)
        raise


if __name__=='__main__':
    main()
