"""Streaming, memory-mapped float32 exports for CCMedFM.

Writes per-split `.npy` arrays with one row per ICU stay, plus Parquet indexes
mapping row_index -> sample_id/source_db/split. Optional compatible Parquet
embedding shards are emitted in the same single inference pass.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ParquetStayStream, collate_stays


def _counts(dataset_dir: Path, max_shards: int) -> dict[int, int]:
    import pyarrow.parquet as pq

    paths = sorted((dataset_dir / 'data').glob('*.parquet'))
    if max_shards:
        paths = paths[:max_shards]
    if not paths:
        raise FileNotFoundError(f'No Parquet data under {dataset_dir / "data"}')
    counts = {0: 0, 1: 0}
    # Only reads the uint8 split column, not the large nested event arrays.
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=65536, columns=['split']):
            v = batch.column(0).to_numpy(zero_copy_only=False)
            n = np.bincount(v.astype(np.int64), minlength=2)
            if len(n) != 2:
                raise ValueError(f'Unexpected split value in {path}')
            counts[0] += int(n[0])
            counts[1] += int(n[1])
    return counts


def _arrow_table(records, d_model, include_embeddings):
    import pyarrow as pa
    table = {
        'sample_id': pa.array([r['sample_id'] for r in records], type=pa.int64()),
        'split': pa.array([r['split'] for r in records], type=pa.uint8()),
        'source_db': pa.array([r['source_db'] for r in records], type=pa.string()),
        'row_index': pa.array([r['row_index'] for r in records], type=pa.int64()),
    }
    if include_embeddings:
        flat = np.stack([r['embedding'] for r in records]).astype(np.float32, copy=False)
        table['embedding'] = pa.FixedSizeListArray.from_arrays(
            pa.array(flat.reshape(-1), type=pa.float32()), list_size=d_model)
    return pa.table(table)


def export_embeddings(model, config, args):
    """Export at most max_export_samples per selected split.

    `max_export_samples=0` exports every record of the selected split(s).
    Use `--export-format npy` (default) for efficient downstream loading;
    `both` also writes the portable Parquet archive. No file contains static
    features or randomized augmentations.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError('Embedding export requires pyarrow: pip install pyarrow') from e

    fmt = args.export_format
    want_npy = fmt in ('npy', 'both')
    want_parquet = fmt in ('parquet', 'both')
    model.eval()
    device = next(model.parameters()).device
    data_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final_output = output_dir / 'embeddings'
    temp = output_dir / '.embeddings_writing'
    backup = output_dir / '.embeddings_previous'
    if backup.exists() and not final_output.exists():
        backup.rename(final_output)
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)

    selected = {'both': (0, 1), 'train': (0,), 'test': (1,)}[args.export_splits]
    available = _counts(data_dir, args.max_shards)
    desired = {sp: min(available[sp], args.max_export_samples)
               if args.max_export_samples else available[sp] for sp in selected}
    if not sum(desired.values()):
        raise ValueError('No samples to export for selected splits')

    import pyarrow as pa
    index_schema = pa.schema([
        pa.field('sample_id', pa.int64()),
        pa.field('split', pa.uint8()),
        pa.field('source_db', pa.string()),
        pa.field('row_index', pa.int64()),
    ])
    state = {}
    for sp in selected:
        if desired[sp] == 0:
            continue
        name = 'train' if sp == 0 else 'test'
        mm = None
        if want_npy:
            mm = np.lib.format.open_memmap(temp / f'{name}_embeddings.npy', mode='w+',
                                           dtype=np.float32,
                                           shape=(desired[sp], config.patient_dim))
        index_writer = pq.ParquetWriter(temp / f'{name}_index.parquet', index_schema,
                                        compression='zstd')
        state[sp] = {'name': name, 'mm': mm, 'writer': index_writer,
                     'rows': [], 'pos': 0}

    source_checkpoint = Path(args.checkpoint or (output_dir / 'checkpoint_last.pt'))
    metadata = {}
    if source_checkpoint.exists():
        # The checkpoint is from our local training script. Read only metadata;
        # encoder weights are already loaded in the calling code.
        ckpt = torch.load(source_checkpoint, map_location='cpu', weights_only=False)
        metadata = {'checkpoint_epoch': int(ckpt.get('epoch', 0)),
                    'checkpoint_global_step': int(ckpt.get('global_step', 0))}
        del ckpt

    ds = ParquetStayStream(data_dir, split=None, shuffle=False,
                           max_shards=args.max_shards)
    loader = DataLoader(ds, batch_size=args.export_batch_size,
                        num_workers=args.num_workers, collate_fn=collate_stays)
    parquet_dir = temp / 'parquet'
    if want_parquet:
        parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_buffer = []
    parquet_part = 0

    def dump_parquet():
        nonlocal parquet_buffer, parquet_part
        if not parquet_buffer:
            return
        tbl = _arrow_table(parquet_buffer, config.patient_dim, include_embeddings=True)
        pq.write_table(tbl, parquet_dir / f'embeddings-{parquet_part:05d}.parquet',
                       compression='zstd')
        parquet_part += 1
        parquet_buffer = []

    def dump_indexes():
        for st in state.values():
            if st['rows']:
                tbl = _arrow_table(st['rows'], config.patient_dim, include_embeddings=False)
                st['writer'].write_table(tbl)
                st['rows'] = []

    completed = False
    try:
        with torch.inference_mode():
            for batch in loader:
                # Drop unselected/already-complete splits before expensive inference.
                picked = []
                remaining = {sp: desired[sp] - state[sp]['pos'] for sp in state}
                for row in batch:
                    sp = row['split']
                    if sp in state and remaining[sp] > 0:
                        picked.append(row)
                        remaining[sp] -= 1
                if picked:
                    vecs = model(picked).detach().float().cpu().numpy()
                    if not np.isfinite(vecs).all():
                        raise FloatingPointError('Nonfinite exported embeddings')
                    for row, vec in zip(picked, vecs):
                        sp = row['split']
                        st = state[sp]
                        idx = st['pos']
                        if st['mm'] is not None:
                            st['mm'][idx] = vec
                        record = {'sample_id': int(row['sample_id']),
                                  'split': int(sp),
                                  'source_db': str(row['source_db']),
                                  'row_index': int(idx)}
                        st['rows'].append(record)
                        if want_parquet:
                            parquet_buffer.append({**record, 'embedding': vec.copy()})
                            if len(parquet_buffer) >= args.export_shard_size:
                                dump_parquet()
                        st['pos'] += 1
                        if len(st['rows']) >= args.export_shard_size:
                            dump_indexes()
                if all(state[sp]['pos'] == desired[sp] for sp in state):
                    break
        if any(state[sp]['pos'] != desired[sp] for sp in state):
            raise RuntimeError('Exported sample counts do not match Parquet split-column counts')
        dump_indexes()
        if want_parquet:
            dump_parquet()
        completed = True
    finally:
        for st in state.values():
            st['writer'].close()
            if st['mm'] is not None:
                st['mm'].flush()
                del st['mm']

    if not completed:
        raise RuntimeError('Embedding export interrupted')

    manifest = {
        'format': fmt,
        'embedding_dtype': 'float32',
        'embedding_dim': config.patient_dim,
        'num_samples': int(sum(st['pos'] for st in state.values())),
        'splits': {
            st['name']: {
                'num_samples': st['pos'],
                'embedding_file': f'{st["name"]}_embeddings.npy' if want_npy else None,
                'index_file': f'{st["name"]}_index.parquet',
                'index_row_order': 'row_index equals embedding matrix row number',
            } for st in state.values()
        },
        'parquet_parts': parquet_part if want_parquet else 0,
        'input_augmentation': 'none',
        'source_checkpoint': str(source_checkpoint),
        **metadata,
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    (temp / 'manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')

    # Replace complete exports only; keep old embeddings until new ones succeed.
    if backup.exists():
        shutil.rmtree(backup)
    if final_output.exists():
        final_output.rename(backup)
    temp.rename(final_output)
    if backup.exists():
        shutil.rmtree(backup)
    print(f'Exported {manifest["num_samples"]} float32 embeddings '
          f'({fmt}) to: {final_output}', flush=True)
    for sp in selected:
        if sp in state:
            print(f'  {state[sp]["name"]}: {state[sp]["pos"]} x {config.patient_dim}', flush=True)
    return manifest
