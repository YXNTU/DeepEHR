"""Validate / index CCMedFM frozen embeddings without copying the full matrices.

The exported .npy arrays are accessed through memory mapping. Joining is ALWAYS
via SAMPLE_ID and exported row_index, never by label CSV order.
"""
from __future__ import annotations
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd


class EmbeddingBank:
    def __init__(self, root: str | Path, registry: pd.DataFrame, expected_dim: int = 768):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f'Embedding folder does not exist: {self.root}')
        manifest_bytes = (self.root / 'manifest.json').read_bytes()
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        self.manifest = json.loads(manifest_bytes.decode('utf-8'))
        if self.manifest.get('format') not in ('npy', 'both'):
            raise ValueError('Export must include numpy (.npy) format')
        self.dim = int(self.manifest['embedding_dim'])
        if self.dim != expected_dim:
            raise ValueError(f'Expected embedding_dim {expected_dim}, found {self.dim}')
        self.arrays = {}
        indexes = []
        for sp, name in ((0, 'train'), (1, 'test')):
            arr = np.load(self.root / f'{name}_embeddings.npy', mmap_mode='r')
            idx = pd.read_parquet(self.root / f'{name}_index.parquet')
            needed = {'sample_id', 'split', 'source_db', 'row_index'}
            if not needed.issubset(idx):
                raise ValueError(f'{name} index missing: {needed - set(idx)}')
            if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != self.dim:
                raise ValueError(f'Invalid {name} embedding shape or dtype: {arr.shape}, {arr.dtype}')
            if len(idx) != len(arr):
                raise ValueError(f'{name} array/index row count mismatch')
            if len(arr) != int(self.manifest['splits'][name]['num_samples']):
                raise ValueError(f'{name} array/manifest row count mismatch')
            idx = idx.loc[:, ['sample_id','split','source_db','row_index']].copy()
            idx['sample_id'] = pd.to_numeric(idx.sample_id, errors='raise').astype('int64')
            idx['row_index'] = pd.to_numeric(idx.row_index, errors='raise').astype('int64')
            if not (idx['split'].astype(int) == sp).all():
                raise ValueError(f'{name} index contains the wrong split')
            if idx.sample_id.duplicated().any():
                raise ValueError(f'{name} duplicated sample_id')
            if idx.row_index.duplicated().any() or not np.array_equal(
                np.sort(idx.row_index.to_numpy()), np.arange(len(arr),dtype=np.int64)
            ):
                raise ValueError(f'{name} row_index must be a permutation of [0, n)')
            idx['export_split'] = sp
            indexes.append(idx)
            self.arrays[sp] = arr
        allidx = pd.concat(indexes, ignore_index=True)
        if allidx.sample_id.duplicated().any():
            raise ValueError('Duplicate sample IDs across embedding train/test')
        reg = registry[['SAMPLE_ID','PARTITION','SOURCE_DB']]
        if reg.SAMPLE_ID.duplicated().any():
            raise ValueError('Registry contains duplicate IDs')
        # All registry rows must retain their registry order.
        joined = reg.merge(allidx, how='left', left_on='SAMPLE_ID', right_on='sample_id',
                           sort=False, validate='one_to_one', indicator=True)
        if not np.array_equal(joined.SAMPLE_ID.to_numpy(np.int64), reg.SAMPLE_ID.to_numpy(np.int64)):
            raise ValueError('Registry index order unexpectedly changed')
        found = (joined['_merge'] == 'both').to_numpy()
        split_expected = np.where(reg.PARTITION.to_numpy() == 'TRAIN',0,1)
        if np.any(found & (joined['export_split'].fillna(-1).to_numpy(dtype=np.int64) != split_expected)):
            raise ValueError('Embedding split conflicts with official registry')
        same_db = joined['source_db'].fillna('').astype(str).str.upper().str.strip().to_numpy() == (
            reg.SOURCE_DB.astype(str).str.upper().str.strip().to_numpy()
        )
        if np.any(found & ~same_db):
            raise ValueError('Embedding source_db conflicts with registry')
        self.present = found
        self.split = np.where(found, split_expected, -1).astype(np.int8)
        self.row_index = joined['row_index'].fillna(-1).to_numpy(dtype=np.int64)
        self.n_missing = int((~found).sum())
        self.n_extra = int(len(allidx) - found.sum())
        if self.n_extra:
            raise ValueError(f'{self.n_extra} embeddings not found in registry')
        if len(allidx) != int(self.manifest['num_samples']):
            raise ValueError('Total embeddings differ from manifest')

    def fetch(self, registry_positions: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
        """Return [n, dim] float32 and a boolean mask of missing/nonfinite rows."""
        positions = np.asarray(registry_positions, dtype=np.int64)
        split = self.split[positions]
        row = self.row_index[positions]
        x = np.zeros((len(positions), self.dim),dtype=np.float32)
        missing = (split < 0)
        for sp in (0,1):
            take = np.flatnonzero(split == sp)
            if len(take):
                x[take] = np.asarray(self.arrays[sp][row[take]],dtype=np.float32)
        missing |= ~np.isfinite(x).all(axis=1)
        return x, missing

    def describe(self) -> dict:
        return dict(embedding_dim=self.dim,manifest_sha256=self.manifest_sha256,checkpoint_epoch=self.manifest.get('checkpoint_epoch'),
                    checkpoint_global_step=self.manifest.get('checkpoint_global_step'),
                    manifest_num_samples=self.manifest['num_samples'],
                    array_train=len(self.arrays[0]),array_test=len(self.arrays[1]),
                    missing_registry_embeddings=self.n_missing,extra_embeddings=self.n_extra,
                    export_input_augmentation=self.manifest.get('input_augmentation'))
