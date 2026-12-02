"""Dynamic past->future time/query sampling and one distributional forecasting head.

Does NOT modify DeepEHR encoder weights/forward, or the on-disk dataset.
Each training example: a strictly historical CSR stay + real future (type,time,value) observations.
Pretraining queries are only OBS events with a valid numeric value.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import csv
import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import IterableDataset
from data import ParquetStayStream, prepare_stay

NO_VALUE = -4.0
N_EVENT_TYPES = 226


def obs_type_ids(dataset_dir: Path) -> np.ndarray:
    path = Path(dataset_dir) / 'event_types.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing event_types.csv (numeric OBS selection): {path}')
    ids=[]
    with path.open('r', encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            if row['TYPE'].strip().upper() == 'OBS':
                ids.append(int(row['EVENT_ID']))
    if not ids or any(not 1 <= i <= N_EVENT_TYPES for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f'Invalid OBS IDs in {path}: {ids}')
    return np.asarray(sorted(ids), dtype=np.int64)


def sample_hash(value: int, seed: int = 0) -> int:
    """Stable SplitMix64: independent of Python randomized hash and row order."""
    mask=(1 << 64)-1
    x=(int(value) + (int(seed) << 1) + 0x9E3779B97F4A7C15) & mask
    x=(x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & mask
    x=(x ^ (x >> 27)) * 0x94D049BB133111EB & mask
    return x ^ (x >> 31)


@dataclass(frozen=True)
class ForecastOptions:
    min_cutoff: float = 8.0
    max_cutoff: float = 40.0
    queries_per_stay: int = 24
    types_per_stay: int = 8
    near_h: float = 4.0
    mid_h: float = 12.0
    max_horizon: float = 0.0  # 0: all future up to 48h
    cutoff_attempts: int = 4

    def validate(self):
        if not (0 < self.min_cutoff < self.max_cutoff < 48):
            raise ValueError('Require 0 < min_cutoff < max_cutoff < 48')
        if not (0 < self.near_h < self.mid_h < 48):
            raise ValueError('Require 0 < near_h < mid_h < 48')
        if self.max_horizon < 0 or self.max_horizon >= 48:
            raise ValueError('max_horizon must be 0 (unlimited) or in (0,48)')
        if min(self.queries_per_stay,self.types_per_stay,self.cutoff_attempts) < 1:
            raise ValueError('queries_per_stay, types_per_stay, cutoff_attempts >=1')


def trim_history(stay: dict, cutoff: float) -> Optional[dict]:
    """Compactly copy historical events; re-index both existing CSR branches.

    This avoids computing type/value embeddings for future observations (which
    the original model's keep_masks would still do), and rules out leakage.
    """
    times=stay['v_time'].numpy()
    keep=np.flatnonzero(times < cutoff)
    if keep.size == 0:
        return None
    n=len(times)
    ids=stay['v_id'].numpy()
    vals=stay['v_value'].numpy()
    old_to_new=np.full(n,-1,dtype=np.int64)
    old_to_new[keep]=np.arange(keep.size,dtype=np.int64)
    ids_new=ids[keep]
    values_new=vals[keep]
    times_new=times[keep]
    var_ids, counts=np.unique(ids_new,return_counts=True)
    var_ptr=np.r_[np.int64(0),np.cumsum(counts,dtype=np.int64)]
    old_patch_idx=stay['patch_event_idx'].numpy()
    new_patch_idx=old_to_new[old_patch_idx]
    new_patch_idx=new_patch_idx[new_patch_idx >= 0]
    if len(new_patch_idx) != len(keep):
        raise AssertionError('Historical time branch lost/duplicated event indices')
    patch_hour, patch_counts=np.unique(np.floor(times_new[new_patch_idx]).astype(np.int64),return_counts=True)
    patch_ptr=np.r_[np.int64(0),np.cumsum(patch_counts,dtype=np.int64)]
    return {
        'sample_id':stay['sample_id'],'split':stay['split'],'source_db':stay['source_db'],
        'v_id':torch.from_numpy(ids_new.copy()),
        'v_time':torch.from_numpy(times_new.copy()),
        'v_value':torch.from_numpy(values_new.copy()),
        'var_ids':torch.from_numpy(var_ids.copy()),
        'var_ptr':torch.from_numpy(var_ptr),
        'patch_hour':torch.from_numpy(patch_hour.copy()),
        'patch_ptr':torch.from_numpy(patch_ptr),
        'patch_event_idx':torch.from_numpy(new_patch_idx.copy()),
    }


def _sample_type_times(indices: np.ndarray, times: np.ndarray, cutoff: float,
                       want: int, rng: np.random.Generator,
                       near_h: float, mid_h: float) -> np.ndarray:
    """Sample without replacement, balancing short/mid/long lag if available."""
    if want <= 0 or indices.size == 0:
        return np.empty(0,dtype=np.int64)
    lag=times[indices]-cutoff
    bands=np.searchsorted(np.asarray([near_h,mid_h]),lag,side='right')
    pools=[rng.permutation(indices[bands == group]) for group in range(3)]
    offset=[0,0,0]; selected=[]
    # Randomized stratification order; avoid hard preference for short lags.
    order=rng.permutation(3)
    while len(selected) < min(want,len(indices)):
        added=False
        for j in order:
            if offset[j] < len(pools[j]):
                selected.append(int(pools[j][offset[j]]))
                offset[j]+=1
                added=True
                if len(selected) == want:
                    break
        if not added:
            break
        order=rng.permutation(3)
    return np.asarray(selected,dtype=np.int64)


def sample_future_queries(stay: dict, cutoff: float, obs_mask: np.ndarray,
                          rng: np.random.Generator, opt: ForecastOptions) -> Optional[dict]:
    ids=stay['v_id'].numpy()
    times=stay['v_time'].numpy()
    values=stay['v_value'].numpy()
    horizon_end=min(48.0, cutoff+opt.max_horizon) if opt.max_horizon else 48.0
    good=(times >= cutoff) & (times < horizon_end) & (values != NO_VALUE)
    good &= np.isfinite(values) & (values >= -3.000001) & (values <= 3.000001)
    good &= obs_mask[ids]
    candidate=np.flatnonzero(good)  # variable-major order, with time order per type
    if not len(candidate):
        return None
    future_ids=ids[candidate]
    unique,start,length=np.unique(future_ids,return_index=True,return_counts=True)
    n_types=min(len(unique), opt.types_per_stay,opt.queries_per_stay)
    chosen=rng.choice(len(unique),size=n_types,replace=False)
    # Equal query budget per chosen Type, distribute remainder randomly.
    quota=np.full(n_types,opt.queries_per_stay//n_types,dtype=np.int64)
    for i in rng.permutation(n_types)[:opt.queries_per_stay % n_types]: quota[i]+=1
    output=[]
    for group,k in zip(chosen,quota):
        loc=candidate[start[group]:start[group]+length[group]]
        output.extend(_sample_type_times(loc,times,cutoff,int(k),rng,opt.near_h,opt.mid_h).tolist())
    if not output:return None
    # Shuffle ordered-by-type list: mini-batch Head not dependent on sorting.
    idx=np.asarray(output,dtype=np.int64)
    idx=idx[rng.permutation(len(idx))]
    old_ids=stay['var_ids'].numpy()
    old_ptr=stay['var_ptr'].numpy()
    # Previous observed VALUE of the exact same Type (persistence baseline).
    baselines=np.full(len(idx),np.nan,dtype=np.float32)
    for eid in np.unique(ids[idx]):
        group=np.searchsorted(old_ids,eid)
        if group >= len(old_ids) or old_ids[group] != eid:
            continue
        lo,hi=int(old_ptr[group]),int(old_ptr[group+1])
        cut=np.searchsorted(times[lo:hi],cutoff,side='left')
        hist_indices=np.arange(lo,lo+cut,dtype=np.int64)
        valid_hist=hist_indices[values[hist_indices] != NO_VALUE]
        if valid_hist.size:
            baselines[ids[idx] == eid]=values[valid_hist[-1]]
    return {'ids':ids[idx].astype(np.int64,copy=False),
            'times':times[idx].astype(np.float32,copy=False),
            'values':values[idx].astype(np.float32,copy=False),
            'baseline':baselines,
            'cutoff':float(cutoff),
            'n_types':n_types}


def build_forecast_example(stay:dict,obs_mask:np.ndarray,rng:np.random.Generator,
                           opt:ForecastOptions):
    """One random cutoff, multiple real future values. Bounded retries for sparse stays."""
    times=stay['v_time'].numpy()
    vals=stay['v_value'].numpy()
    ids=stay['v_id'].numpy()
    numeric=obs_mask[ids] & (vals != NO_VALUE) & (vals >= -3.000001) & (vals <= 3.000001)
    numeric_times=times[numeric]
    if numeric_times.size == 0 or len(times) < 2:return None
    # For a valid split, at least one historical event must precede cutoff,
    # and at least one future OBS measurement must follow cutoff.
    low=max(opt.min_cutoff,float(times.min())+1e-4)
    high=min(opt.max_cutoff,float(numeric_times.max())-1e-4)
    if high <= low:return None
    for _ in range(opt.cutoff_attempts):
        cutoff=float(rng.uniform(low,high))
        # If max_horizon limits lookahead, some gaps will be unlabelled; retry.
        queries=sample_future_queries(stay,cutoff,obs_mask,rng,opt)
        if queries is None:continue
        history=trim_history(stay,cutoff)
        if history is None:continue
        return {'history':history,'queries':queries}
    return None


class ForecastStayStream(IterableDataset):
    """Same immutable parquet dataset; deterministic patient-level train/val separation."""
    def __init__(self, dataset_dir: Path, obs_ids: np.ndarray, opt: ForecastOptions,
                 seed:int=42,epoch:int=0, validation:bool=False,val_fraction:float=0.02,
                 source_split:str='train',max_shards:int=0,max_samples:int=0,
                 read_batch_size:int=64):
        super().__init__()
        self.dataset_dir=Path(dataset_dir)
        self.obs_mask=np.zeros(N_EVENT_TYPES+1,dtype=np.bool_)
        self.obs_mask[np.asarray(obs_ids,dtype=np.int64)]=True
        self.opt=opt;opt.validate()
        self.seed=seed;self.epoch=epoch;self.validation=validation
        self.val_fraction=val_fraction;self.source_split=source_split
        self.max_shards=max_shards;self.max_samples=max_samples
        self.read_batch_size=read_batch_size
        if not 0 <= val_fraction < 1: raise ValueError('val_fraction must be in [0,1)')
        if source_split not in ('all','train'):raise ValueError('source_split must be all or train')

    def __iter__(self):
        threshold=round(self.val_fraction*100000)
        validate=self.validation
        seed=self.seed
        def keep(row):
            # A stable patient-level SSL validation partition (not downstream test).
            if self.source_split=='train' and int(row['split']) != 0:return False
            is_val=(sample_hash(int(row['sample_id']), seed) % 100000) < threshold
            return is_val if validate else not is_val
        ds=ParquetStayStream(self.dataset_dir,split=None,shuffle=True,
                             seed=seed+(100003 if validate else self.epoch),read_batch_size=self.read_batch_size,
                             max_shards=self.max_shards,max_samples=0,row_filter=keep)
        yielded=0
        self.total_examined=0
        self.total_skipped=0
        self.total_yielded=0
        for row in ds:
            self.total_examined+=1
            # Per stay deterministic; invariant to data loading order and resumed epochs.
            local_seed=sample_hash(row['sample_id'],seed+(-1 if validate else self.epoch))
            rng=np.random.default_rng(local_seed)
            ex=build_forecast_example(row,self.obs_mask,rng,self.opt)
            if ex is None:
                self.total_skipped+=1
                continue
            yield ex
            yielded+=1
            self.total_yielded+=1
            if self.max_samples and yielded>=self.max_samples:return


def collate_forecast(batch:list[dict]):
    history=[item['history'] for item in batch]
    sizes=[len(item['queries']['ids']) for item in batch]
    patient=np.repeat(np.arange(len(batch),dtype=np.int64),sizes)
    return {
        'history':history,
        'patient':torch.from_numpy(patient),
        'type_id':torch.from_numpy(np.concatenate([a['queries']['ids'] for a in batch])),
        'time':torch.from_numpy(np.concatenate([a['queries']['times'] for a in batch])),
        'value':torch.from_numpy(np.concatenate([a['queries']['values'] for a in batch])),
        'baseline':torch.from_numpy(np.concatenate([a['queries']['baseline'] for a in batch])),
        'cutoff':torch.from_numpy(np.asarray([a['queries']['cutoff'] for a in batch],dtype=np.float32)),
        'sample_id':torch.from_numpy(np.asarray([h['sample_id'] for h in history],dtype=np.int64)),
        'db':[h['source_db'] for h in history],
        'q_per_patient':sizes,
        'events_in_history':sum(len(h['v_id']) for h in history),
    }


class TimeConditioning(nn.Module):
    def __init__(self, out_dim=64, frequencies=16):
        super().__init__()
        self.register_buffer('freq', 2.0 ** torch.arange(frequencies).float(),persistent=False)
        self.mlp=nn.Sequential(nn.Linear(3*(1+2*frequencies),128),nn.SiLU(),nn.Linear(128,out_dim))

    def forward(self, cutoff:torch.Tensor, future:torch.Tensor):
        u=torch.stack([cutoff/48.0,(future-cutoff)/48.0,future/48.0],dim=-1)
        f=2.0*math.pi*u.unsqueeze(-1)*self.freq
        features=torch.cat([u,torch.sin(f).flatten(-2),torch.cos(f).flatten(-2)],dim=-1)
        return self.mlp(features)


class DistributionHead(nn.Module):
    """Query-conditioned 3-component Gaussian mixture over normalized OBS values."""
    def __init__(self,patient_dim:int=768,type_dim:int=768,n_components:int=3,
                 hidden:int=384,min_std:float=0.05):
        super().__init__()
        if n_components < 1 or min_std <= 0:raise ValueError('Invalid GMM configuration')
        self.n_components=n_components
        self.min_std=min_std
        self.type_proj=nn.Sequential(nn.Linear(type_dim,96),nn.LayerNorm(96),nn.SiLU())
        self.time_enc=TimeConditioning(64)
        self.net=nn.Sequential(nn.Linear(patient_dim+96+64,hidden),nn.LayerNorm(hidden),nn.SiLU(),
                               nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,3*n_components))

    def forward(self,z:torch.Tensor,type_embedding:torch.Tensor,
                type_ids:torch.Tensor,patient:torch.Tensor,
                cutoff:torch.Tensor,future:torch.Tensor):
        x=torch.cat([z[patient],self.type_proj(type_embedding[type_ids]),
                     self.time_enc(cutoff[patient],future)],dim=-1)
        params=self.net(x).reshape(-1,3,self.n_components)
        logpi=torch.log_softmax(params[:,0].float(),dim=-1)
        means=3.0*torch.tanh(params[:,1].float())
        std=torch.nn.functional.softplus(params[:,2].float())+self.min_std
        std=std.clamp(max=5.0)
        return logpi,means,std


def gmm_nll(logpi,means,std,target,clip_aware=True):
    """FP32 stable density; at +-3 use censored tail probability, not point density."""
    with torch.autocast(device_type=target.device.type,enabled=False):
        y=target.float()[:,None]
        m=means.float();s=std.float();p=logpi.float()
        z=(y-m)/s
        log_density=-0.5*z.square()-s.log()-0.5*math.log(2.0*math.pi)
        if clip_aware:
            log_density=torch.where(y <= -3.0+1e-5,torch.special.log_ndtr((-3.0-m)/s),log_density)
            log_density=torch.where(y >= 3.0-1e-5,torch.special.log_ndtr((m-3.0)/s),log_density)
        logp=torch.logsumexp(p+log_density,dim=-1)
        return -logp


def type_patient_balanced_loss(nll:torch.Tensor,patient:torch.Tensor,
                               type_ids:torch.Tensor,batch_size:int):
    """Equal Types within each stay, then equal stays within each batch."""
    group=patient*(N_EVENT_TYPES+1)+type_ids
    unique,inv=torch.unique(group,sorted=False,return_inverse=True)
    ng=unique.size(0)
    sums=torch.zeros(ng,device=nll.device,dtype=nll.dtype).index_add(0,inv,nll)
    counts=torch.bincount(inv,minlength=ng).to(nll.dtype)
    means=sums/counts.clamp_min(1)
    group_patient=torch.div(unique,N_EVENT_TYPES+1,rounding_mode='floor')
    per_patient=torch.zeros(batch_size,device=nll.device,dtype=nll.dtype).index_add(0,group_patient,means)
    per_patient_counts=torch.bincount(group_patient,minlength=batch_size).to(nll.dtype)
    return (per_patient/per_patient_counts.clamp_min(1)).mean()


def predicted_mean(logpi,means):
    return (logpi.exp()*means).sum(-1)


def gmm_pit(logpi,means,std,target,clip_aware=True,random_u=None):
    """Randomized probability integral transform (PIT) for clipped point masses.

    If random_u is omitted, midpoint PIT is used (less useful for calibration).
    """
    y=target.float().unsqueeze(1)
    cdf=(logpi.exp()*torch.special.ndtr((y-means)/std)).sum(-1)
    if clip_aware:
        low=(logpi.exp()*torch.special.ndtr((-3.0-means)/std)).sum(-1)
        high=(logpi.exp()*torch.special.ndtr((3.0-means)/std)).sum(-1)
        if random_u is None:
            random_u=torch.full_like(cdf,0.5)
        cdf=torch.where(target <= -3.0+1e-5,low*random_u,cdf)
        cdf=torch.where(target >= 3.0-1e-5,high+(1-high)*random_u,cdf)
    return cdf.clamp(0,1)
