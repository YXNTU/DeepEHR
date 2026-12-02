"""Streaming DeepEHR Parquet reader. Imports pyarrow lazily (smoke test needs no dataset)."""
from __future__ import annotations
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

DATA_COLUMNS=(
    'sample_id','split','source_db',
    'var_ids','var_ptr','v_id','v_time','v_value',
    'patch_hour','patch_ptr','patch_event_idx'
)


def prepare_stay(row:dict) -> dict:
    """Validate CSR indexing; retain original event indexes shared by two branches."""
    def arr(k,dtype):
        v=row.get(k)
        if v is None:raise ValueError(f'Sample {row.get("sample_id")}: missing field {k}')
        return np.asarray(v,dtype=dtype).reshape(-1)
    ids=arr('v_id',np.int64)
    if len(ids)==0: raise ValueError('Input dataset contains a zero-event stay')
    times=arr('v_time',np.float32);values=arr('v_value',np.float32)
    if len(ids)!=len(times) or len(ids)!=len(values):raise ValueError('Inconsistent observation-array lengths')
    vp=arr('var_ptr',np.int64);vid=arr('var_ids',np.int64)
    pp=arr('patch_ptr',np.int64);ph=arr('patch_hour',np.int64);pi=arr('patch_event_idx',np.int64)
    if len(vp)!=len(vid)+1 or len(pp)!=len(ph)+1:raise ValueError('Invalid pointer-array lengths')
    if vp[0]!=0 or vp[-1]!=len(ids) or np.any(np.diff(vp)<0):raise ValueError('Invalid variable pointers')
    if pp[0]!=0 or pp[-1]!=len(pi) or np.any(np.diff(pp)<0):raise ValueError('Invalid patch pointers')
    if len(pi)!=len(ids) or np.any(pi<0) or np.any(pi>=len(ids)):
        raise ValueError('Patch event indexes out of bounds or incomplete')
    if np.any(ids<1) or np.any(ids>226):raise ValueError('Event IDs must be 1..226')
    if np.any(vid<1) or np.any(vid>226):raise ValueError('var_ids must be 1..226')
    if np.any(ph<0) or np.any(ph>=48):raise ValueError('patch_hour must be 0..47')
    if np.any(np.diff(ph)<=0):raise ValueError('patch_hour must be strictly ascending')
    if np.any(~np.isfinite(times)) or np.any(~np.isfinite(values)):
        raise ValueError('Nonfinite event time or value')
    # Same consistency checks as before, now vectorised rather than running
    # one Python/numpy loop per Type and hour for ~420k ICU stays each epoch.
    if not np.array_equal(ids,np.repeat(vid,np.diff(vp))):
        raise ValueError('var_ptr does not match v_id')
    if not np.array_equal(np.floor(times[pi]).astype(np.int64),np.repeat(ph,np.diff(pp))):
        raise ValueError('patch hour does not match indexed v_time')
    return {
        'sample_id':int(row['sample_id']),'split':int(row['split']),
        'source_db':str(row.get('source_db') or ''),
        'v_id':torch.from_numpy(ids),
        'v_time':torch.from_numpy(times),
        'v_value':torch.from_numpy(values),
        'var_ids':torch.from_numpy(vid),
        'var_ptr':torch.from_numpy(vp),
        'patch_hour':torch.from_numpy(ph),
        'patch_ptr':torch.from_numpy(pp),
        'patch_event_idx':torch.from_numpy(pi),
    }


class ParquetStayStream(IterableDataset):
    def __init__(self,dataset_dir:str|Path,split:int|None=0,shuffle:bool=False,
                 seed:int=42,read_batch_size:int=64,max_shards:int=0,max_samples:int=0,row_filter=None):
        super().__init__()
        self.dataset_dir=Path(dataset_dir)
        self.split=split;self.shuffle=shuffle;self.seed=seed
        self.read_batch_size=read_batch_size
        self.max_shards=max_shards;self.max_samples=max_samples
        self.row_filter=row_filter
        self.paths=sorted((self.dataset_dir/'data').glob('*.parquet'))
        if not self.paths:raise FileNotFoundError(f'No Parquet files under {self.dataset_dir/"data"}')
        if max_shards:self.paths=self.paths[:max_shards]

    def __iter__(self):
        try:import pyarrow.parquet as pq
        except ImportError as e:raise ImportError('Install pyarrow: pip install pyarrow') from e
        worker=get_worker_info();paths=list(self.paths)
        if worker is not None:
            paths=paths[worker.id::worker.num_workers]
        rng=random.Random(self.seed+int(torch.initial_seed()%1_000_000))
        if self.shuffle:rng.shuffle(paths)
        yielded=0
        for path in paths:
            parquet=pq.ParquetFile(path)
            schema=set(parquet.schema_arrow.names)
            missing=set(DATA_COLUMNS)-schema
            if missing:raise ValueError(f'{path.name} missing columns: {missing}')
            for batch in parquet.iter_batches(batch_size=self.read_batch_size,columns=list(DATA_COLUMNS)):
                rows=batch.to_pylist()
                if self.shuffle:rng.shuffle(rows)
                for row in rows:
                    if self.split is not None and int(row['split'])!=self.split:continue
                    if self.row_filter is not None and not self.row_filter(row):continue
                    yield prepare_stay(row)
                    yielded+=1
                    if self.max_samples and yielded>=self.max_samples:return


def collate_stays(rows):return rows


def load_biolord(dataset_dir:str|Path):
    path=Path(dataset_dir)/'type_embeddings.npy'
    if not path.exists():raise FileNotFoundError(path)
    embedding=np.load(path,allow_pickle=False)
    if embedding.shape!=(227,768):raise ValueError(f'Expected (227,768), got {embedding.shape}')
    return embedding


def make_synthetic_stays(n=4,seed=123):
    """Tiny CSR dataset for verifying model, gradients and export without pyarrow."""
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(n):
        nevents=9+i*3
        ids=rng.integers(1,6,size=nevents)
        times=rng.uniform(0,48,size=nevents).astype(np.float32)
        values=rng.normal(size=nevents).astype(np.float32)
        values[0]=-4.0
        order=np.lexsort((times,ids));ids=ids[order];times=times[order];values=values[order]
        v_ids=np.unique(ids);p=[0]
        for eid in v_ids:p.append(p[-1]+int(np.sum(ids==eid)))
        hours=np.floor(times).astype(np.int64)
        ph=np.unique(hours);pp=[0];event_idx=[]
        for hour in ph:
            index=np.where(hours==hour)[0].tolist()
            event_idx.extend(index);pp.append(len(event_idx))
        rows.append(prepare_stay(dict(sample_id=i,split=(i%4==3),source_db='SYNTH',
            var_ids=v_ids,var_ptr=p,v_id=ids,v_time=times,v_value=values,
            patch_hour=ph,patch_ptr=pp,patch_event_idx=event_idx)))
    return rows
