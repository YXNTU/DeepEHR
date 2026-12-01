"""Shared paths, split/label loading, deterministic validation, and result I/O."""
from __future__ import annotations
import json, os, random, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASELINE = Path(__file__).resolve().parent
PROJECT = BASELINE.parent
TASK_FILES = {'mortality':'mortality.csv', 'los':'los_6class.csv',
              'readmission':'icu_readmission_5class.csv', 'phenotyping':'phenotyping.csv',
              'procedure':'procedure_after48.csv', 'medication':'medication_after48.csv'}
TASK_KINDS = {'mortality':'binary', 'los':'multiclass','readmission':'multiclass',
              'phenotyping':'multilabel','procedure':'multilabel','medication':'multilabel'}
TASK_NCLASS = {'mortality':2,'los':6,'readmission':5,'phenotyping':42}
META_COLS={'SAMPLE_ID','SPLIT','PARTITION','SOURCE_DB','STAY','SOURCE_STAY','DB','DATABASE',
           'LABEL','TARGET','Y_TRUE','ELIGIBLE','N_VALID','N_LABELS','PATIENT_ID','ENCOUNTER_ID','TARGET_INDEX','EVENT_SHARD','TARGET_HOURS','HOURS'}


def say(msg):
    print(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}',flush=True)


def json_save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    os.replace(temp,path)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    except ImportError:pass


def registry_read(dataset):
    path=Path(dataset)/'train_test.csv'
    if not path.is_file():raise FileNotFoundError(path)
    d=pd.read_csv(path,encoding='utf-8-sig',low_memory=False)
    req={'SAMPLE_ID','PARTITION','SOURCE_DB'}
    if not req.issubset(d):raise ValueError(f'{path}: missing {req-set(d)}')
    d['SAMPLE_ID']=pd.to_numeric(d['SAMPLE_ID'],errors='raise').astype('int64')
    d['PARTITION']=d.PARTITION.astype(str).str.strip().str.upper()
    if d.SAMPLE_ID.isna().any() or d.SAMPLE_ID.duplicated().any() or not d.PARTITION.isin(['TRAIN','TEST']).all():
        raise ValueError('Registry has invalid IDs, duplicate IDs or invalid splits')
    return d[['SAMPLE_ID','PARTITION','SOURCE_DB']]


class TaskData:
    def __init__(self,dataset,registry,task,allow_missing=False):
        self.task=task;self.kind=TASK_KINDS[task];self.file=Path(dataset)/'LABEL'/TASK_FILES[task]
        if not self.file.is_file():raise FileNotFoundError(self.file)
        df=pd.read_csv(self.file,encoding='utf-8-sig',low_memory=False)
        if 'SAMPLE_ID' not in df:raise ValueError(f'{self.file}: missing SAMPLE_ID')
        df['SAMPLE_ID']=pd.to_numeric(df.SAMPLE_ID,errors='raise').astype('int64')
        if df.SAMPLE_ID.duplicated().any():raise ValueError(f'{task}: duplicate SAMPLE_ID')
        ids=registry.SAMPLE_ID.to_numpy(np.int64)
        row_lookup=pd.Index(ids)
        loc=row_lookup.get_indexer(df.SAMPLE_ID.to_numpy(np.int64))
        nbad=int((loc<0).sum())
        if nbad and not allow_missing:raise ValueError(f'{task}: {nbad} labels without registry SAMPLE_ID')
        if nbad:df=df.loc[loc>=0].reset_index(drop=True);loc=loc[loc>=0]
        self.pos=loc.astype(np.int64)
        self.sid=df.SAMPLE_ID.to_numpy(np.int64)
        self.db=registry.SOURCE_DB.to_numpy()[loc]
        self.parts=registry.PARTITION.to_numpy()[loc]
        if 'SPLIT' in df and not np.array_equal(df.SPLIT.astype(str).str.upper().str.strip().to_numpy(),self.parts):
            raise ValueError(f'{task}: SPLIT disagreement with registry')
        if 'PARTITION' in df and not np.array_equal(df.PARTITION.astype(str).str.upper().str.strip().to_numpy(),self.parts):
            raise ValueError(f'{task}: PARTITION disagreement with registry')
        if 'SOURCE_DB' in df and not np.array_equal(df.SOURCE_DB.astype(str).to_numpy(),self.db.astype(str)):
            raise ValueError(f'{task}: SOURCE_DB disagreement with registry')
        if self.kind=='multilabel':
            self.names=[c for c in df.columns if c.upper() not in META_COLS]
            if not self.names:raise ValueError(f'{task}: no target columns')
            if task=='phenotyping' and len(self.names)!=42:raise ValueError(f'Expected 42 phenotypes, got {len(self.names)}')
            self.y=df[self.names].apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float32, copy=True)
            good=np.isfinite(self.y)&np.isin(self.y,[0,1]);self.y[~good]=-1
            usable=good.any(axis=1)
        else:
            if 'LABEL' not in df:raise ValueError(f'{task}: missing LABEL')
            self.y=pd.to_numeric(df.LABEL,errors='coerce').to_numpy(dtype=np.float32, copy=True)
            nc=TASK_NCLASS[task]
            usable=np.isfinite(self.y)&(self.y>=0)&(self.y<nc)&(self.y==np.floor(self.y))
            self.names=['LABEL'] if self.kind=='binary' else [str(k) for k in range(nc)]
        self.invalid=int((~usable).sum())
        self.invalid_test=int(np.count_nonzero((~usable)&(self.parts=='TEST')))
        self.invalid_train=int(np.count_nonzero((~usable)&(self.parts=='TRAIN')))
        if self.invalid:
            self.pos=self.pos[usable];self.sid=self.sid[usable];self.parts=self.parts[usable]
            self.db=self.db[usable];self.y=self.y[usable]
        self.train=np.flatnonzero(self.parts=='TRAIN')
        self.test=np.flatnonzero(self.parts=='TEST')
        if not len(self.train) or not len(self.test):raise ValueError(f'{task}: no train/test samples')
        say(f'[task {task}] Train={len(self.train):,}, Test={len(self.test):,}, targets={len(self.names)}, invalid={self.invalid}')

    def split(self,seed=42,val_fraction=.1):
        """Same SAMPLE_ID hash split as legacy GRU-D/ConCare."""
        train = self.train
        ids = self.sid[train].astype(np.uint64)
        hashed = (
            (
                ids * np.uint64(11400714819323198485)
                + np.uint64(seed)
            ) >> np.uint64(32)
        ) % np.uint64(100000)
        is_val = hashed < (val_fraction * 100000)
        tr, va = train[~is_val], train[is_val]
        if not len(tr) or not len(va):
            raise ValueError(f"{self.task}: empty TRAIN or VAL")
        return tr, va, self.test



def resolve_dataset(value=None):
    ds=Path(value).expanduser().resolve() if value else PROJECT/'HarmoICU'/'dataset'
    if not (ds/'train_test.csv').is_file():raise FileNotFoundError(f'Cannot locate dataset: {ds}')
    return ds


def resolve_cache(value=None):
    return Path(value).expanduser().resolve() if value else BASELINE/'cache'/'four_baselines_aligned'


def resolve_result(value=None):
    return Path(value).expanduser().resolve() if value else BASELINE/'result_aligned'
