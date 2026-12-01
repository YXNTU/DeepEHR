"""CCMedFM: variable-first + hour-patch-first, four independently configurable query aggregators.

Only the variable-within and patch-across blocks use adapted Dual-Calendar RoPE.
Learnable CLS queries have no meaningful clinical position; rotary rotations are
applied ONLY to data-to-data attention. A continuous-time feature embedding lets
CLS tokens access absolute elapsed time without inventing timestamps for CLS.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from typing import Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    d_model: int = 192
    patient_dim: int = 768
    num_heads: int = 6
    ff_multiplier: int = 3
    dropout: float = 0.0
    var_within_queries: int = 4
    var_across_queries: int = 4
    patch_within_queries: int = 4
    patch_across_queries: int = 4
    var_within_layers: int = 3
    var_across_layers: int = 3
    patch_within_layers: int = 3
    patch_across_layers: int = 3
    max_group_events: int = 128
    groups_per_batch: int = 24
    rope_position_dims: int = 12  # 12/32 dims per head: sequence index
    rope_time_dims: int = 20      # 20/32 dims per head: elapsed time in hours
    trainable_biolord: bool = False
    num_event_types: int = 226
    projector_hidden: int = 1536
    projector_dim: int = 768

    def validate(self):
        if self.d_model % self.num_heads:
            raise ValueError('d_model must be divisible by num_heads')
        head = self.d_model // self.num_heads
        if any(x < 0 or x % 2 for x in (self.rope_position_dims, self.rope_time_dims)):
            raise ValueError('RoPE dimensions must be nonnegative and even')
        if self.rope_position_dims + self.rope_time_dims > head:
            raise ValueError('RoPE dims exceed per-head dim')
        if self.max_group_events < 2 or self.groups_per_batch < 1:
            raise ValueError('max_group_events >= 2 and groups_per_batch >= 1 required')
        for name in ('var_within_queries','var_across_queries','patch_within_queries','patch_across_queries',
                     'var_within_layers','var_across_layers','patch_within_layers','patch_across_layers'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be >= 1')


class ElapsedTimeEmbedding(nn.Module):
    """Absolute elapsed-hour features; needed for CLS readout of a lone event/patch."""
    def __init__(self, width: int):
        super().__init__()
        self.register_buffer('periods', torch.tensor([0.25, 0.5, 1., 2., 4., 6., 12., 24., 48., 96.]), persistent=False)
        self.net = nn.Sequential(nn.Linear(21, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float()
        phases = (2.0 * math.pi) * t[..., None] / self.periods
        feature = torch.cat([torch.sin(phases), torch.cos(phases), (t / 48.)[..., None]], -1)
        return self.net(feature)


def _apply_rotary(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    # x: [B,H,L,rot_dim] and sin/cos: [B,1,L,rot_dim/2]
    a = x[..., 0::2]
    b = x[..., 1::2]
    return torch.stack((a*cos - b*sin, a*sin + b*cos), dim=-1).flatten(-2)


class DualCalendarAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, temporal: bool):
        super().__init__()
        self.d = cfg.d_model
        self.heads = cfg.num_heads
        self.dh = cfg.d_model // cfg.num_heads
        self.posdim = cfg.rope_position_dims if temporal else 0
        self.timedim = cfg.rope_time_dims if temporal else 0
        self.temporal = temporal
        self.qkv = nn.Linear(self.d, 3*self.d)
        self.out = nn.Linear(self.d, self.d)
        self.dropout = nn.Dropout(cfg.dropout)
        # These are elapsed-hour periods rather than true wall-clock/calendar metadata.
        time_periods = [0.25, 0.5, 1., 2., 4., 6., 12., 24., 48., 96., 168., 336., 672.]
        if self.timedim // 2 > len(time_periods):
            time_periods += [1344. * 2**i for i in range(self.timedim//2 - len(time_periods))]
        self.register_buffer('time_periods', torch.tensor(time_periods[:self.timedim//2]), persistent=False)

    def _dual_rotate(self, x: torch.Tensor, times: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        parts = []
        ofs = 0
        if self.posdim:
            inv_freq = 1. / (10000. ** (torch.arange(0, self.posdim, 2, device=x.device, dtype=torch.float32) / self.posdim))
            phase = positions.float()[...,None] * inv_freq
            parts.append(_apply_rotary(x[...,ofs:ofs+self.posdim], phase.sin()[:,None], phase.cos()[:,None]))
            ofs += self.posdim
        if self.timedim:
            phase = 2*math.pi * times.float()[...,None] / self.time_periods
            parts.append(_apply_rotary(x[...,ofs:ofs+self.timedim], phase.sin()[:,None], phase.cos()[:,None]))
            ofs += self.timedim
        parts.append(x[...,ofs:])
        return torch.cat(parts, dim=-1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor,
                times: Optional[torch.Tensor], positions: Optional[torch.Tensor],
                cls_count: int) -> torch.Tensor:
        """Fused SDPA; preserve *exact* original pairwise-logit semantics.

        Temporal original: CLS-related QK uses raw vectors; data-data uses
        dual-RoPE QK.  A 3-block factorisation makes all four edge classes
        one ordinary SDPA operation, with no explicit N x N FP32 score tensor:

                  q_cls  = [q,   0,   0]     k_cls  = [k, k, 0]
                  q_data = [0,   q,  R(q)]   k_data = [k, 0, R(k)]

        Thus CLS->CLS, CLS->data and data->CLS are raw, while data->data
        is rotary.  The SDPA scale is explicitly that of the ORIGINAL dh.
        Values are padded to match 3*dh so CUDA fused kernels can be selected
        even on PyTorch builds requiring equal Q/K/V head dimensions.
        """
        b,l,_ = x.shape
        q,k,v = self.qkv(x).reshape(b,l,3,self.heads,self.dh).permute(2,0,3,1,4).unbind(0)
        if self.temporal:
            assert times is not None and positions is not None
            qr = self._dual_rotate(q,times,positions).to(dtype=q.dtype)
            kr = self._dual_rotate(k,times,positions).to(dtype=k.dtype)
            zc = torch.zeros_like(q[:,:,:cls_count])
            zd = torch.zeros_like(q[:,:,cls_count:])
            q1 = torch.cat((q[:,:,:cls_count],zd),dim=2)
            q2 = torch.cat((zc,q[:,:,cls_count:]),dim=2)
            q3 = torch.cat((zc,qr[:,:,cls_count:]),dim=2)
            k1 = k
            k2 = torch.cat((k[:,:,:cls_count],zd),dim=2)
            k3 = torch.cat((zc,kr[:,:,cls_count:]),dim=2)
            q = torch.cat((q1,q2,q3),dim=-1)
            k = torch.cat((k1,k2,k3),dim=-1)
            v = torch.cat((v,torch.zeros_like(v),torch.zeros_like(v)),dim=-1)
        # True in an SDPA boolean mask means a valid key.
        attention = F.scaled_dot_product_attention(
            q,k,v,attn_mask=valid[:,None,None,:],
            dropout_p=self.dropout.p if self.training else 0.0,
            scale=self.dh**-0.5)
        if self.temporal: attention=attention[...,:self.dh]
        out=attention.transpose(1,2).contiguous().reshape(b,l,self.d)
        return self.out(out)*valid.unsqueeze(-1)


class AttentionBlock(nn.Module):
    def __init__(self,cfg: ModelConfig, temporal: bool):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = DualCalendarAttention(cfg,temporal)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(nn.Linear(cfg.d_model,cfg.d_model*cfg.ff_multiplier),
                                nn.GELU(),nn.Dropout(cfg.dropout),
                                nn.Linear(cfg.d_model*cfg.ff_multiplier,cfg.d_model),
                                nn.Dropout(cfg.dropout))

    def forward(self,x,valid,times,positions,nq):
        x = x + self.attn(self.norm1(x),valid,times,positions,nq)
        x = x + self.ff(self.norm2(x))
        return x * valid.unsqueeze(-1)


class QueryAggregator(nn.Module):
    """Multi-CLS self-attention followed by concat; hierarchical chunking for long groups."""
    def __init__(self,cfg:ModelConfig,nqueries:int,nlayers:int,outdim:int,temporal:bool):
        super().__init__()
        self.d = cfg.d_model
        self.nq = nqueries
        self.outdim = outdim
        self.temporal = temporal
        self.cap = cfg.max_group_events
        self.group_batch = cfg.groups_per_batch
        self.queries = nn.Parameter(torch.randn(nqueries,self.d) * 0.02)
        self.layers = nn.ModuleList([AttentionBlock(cfg,temporal) for _ in range(nlayers)])
        self.output_norm = nn.LayerNorm(self.d)
        # Stage 1 concat (nq*d) -> d; final stage concat (nq*d) -> patient_dim.
        self.project = nn.Identity() if nqueries*self.d == outdim else nn.Linear(nqueries*self.d,outdim)
        self.rechunk_project = nn.Identity() if outdim == self.d else nn.Linear(outdim,self.d)

    def _batch_small(self, groups: list[torch.Tensor], ts: list[Optional[torch.Tensor]]) -> torch.Tensor:
        """Pack padded input with a SINGLE GPU index_copy instead of N writes."""
        n=len(groups)
        lengths=[len(x) for x in groups]
        width=max(lengths)
        device=groups[0].device
        # These are purely structural indices; constructing them on the CPU
        # avoids hundreds of tiny CUDA kernels and GPU synchronisations.
        row=np.repeat(np.arange(n,dtype=np.int64),lengths)
        col=np.concatenate([np.arange(k,dtype=np.int64) for k in lengths])
        rows=torch.from_numpy(row).to(device=device)
        cols=torch.from_numpy(col).to(device=device)
        flat_idx=rows*width+cols
        data=torch.zeros(n*width,self.d,device=device,dtype=groups[0].dtype)
        data=data.index_copy(0,flat_idx,torch.cat(groups,dim=0)).view(n,width,self.d)
        valid=torch.zeros(n,self.nq+width,dtype=torch.bool,device=device)
        valid[:,:self.nq]=True
        valid.view(-1).index_fill_(0,rows*(self.nq+width)+self.nq+cols,True)
        if self.temporal:
            if any(t is None for t in ts):
                raise ValueError('temporal aggregator requires timestamps')
            loc=rows*(self.nq+width)+self.nq+cols
            t=torch.zeros(n*(self.nq+width),device=device,dtype=torch.float32)
            t=t.index_copy(0,loc,torch.cat(ts).float()).view(n,self.nq+width)
            p=torch.zeros(n*(self.nq+width),device=device,dtype=torch.float32)
            p=p.index_copy(0,loc,cols.float()).view(n,self.nq+width)
        else:
            t=p=None
        query=self.queries.unsqueeze(0).expand(n,-1,-1)
        h=torch.cat((query,data),dim=1)
        for layer in self.layers:
            h=layer(h,valid,t,p,self.nq)
        output=self.output_norm(h[:,:self.nq]).reshape(n,self.nq*self.d)
        return self.project(output)

    def forward_groups(self,groups:list[torch.Tensor],ts:Optional[list[Optional[torch.Tensor]]]=None) -> torch.Tensor:
        if not groups: raise ValueError('At least one nonempty group required')
        if ts is None: ts=[None]*len(groups)
        # Split only groups over memory cap. Shared aggregator parameters are used
        # at both chunk and merge levels; chunk summaries have mean elapsed time.
        # No event is silently truncated.
        small_x,small_t=[],[]
        group_chunks=[]
        for x,t in zip(groups,ts):
            if len(x)==0: raise ValueError('Empty group is not allowed')
            indices=[]
            for start in range(0,len(x),self.cap):
                end=min(start+self.cap,len(x))
                indices.append(len(small_x))
                small_x.append(x[start:end])
                small_t.append(None if t is None else t[start:end])
            group_chunks.append(indices)
        # Length bucketing reduces padding without changing outputs/order.
        # Sorting only reorders independent groups, not event sequences.
        order=sorted(range(len(small_x)),key=lambda i: len(small_x[i]))
        leaves=[None]*len(small_x)
        for start in range(0,len(order),self.group_batch):
            ids=order[start:start+self.group_batch]
            packed=self._batch_small([small_x[i] for i in ids],[small_t[i] for i in ids])
            for j,idx in enumerate(ids): leaves[idx]=packed[j]
        leaf=torch.stack(leaves,dim=0)
        if all(len(i)==1 for i in group_chunks):
            return leaf
        # Breadth-first batched merges.  The reference implementation invoked
        # self.forward_groups([summaries]) separately for every long Type/Patch,
        # potentially causing hundreds of tiny attention launches on HiRID.
        # Here *all* parent groups at the same hierarchy level are processed
        # together.  Data order, temporal chunk-centres, shared parameters,
        # and the number of attention layers per hierarchy level stay intact.
        merged: list[torch.Tensor | None] = [None] * len(group_chunks)
        next_groups: list[torch.Tensor] = []
        next_times: list[torch.Tensor] = []
        next_owners: list[int] = []
        for owner, chunks in enumerate(group_chunks):
            if len(chunks) == 1:
                merged[owner] = leaf[chunks[0]]
                continue
            # Must be identical to the reference implementation: a linear
            # projection of child summaries, not a mean/max over events.
            summaries = self.rechunk_project(leaf[chunks])
            next_groups.append(summaries)
            next_owners.append(owner)
            if self.temporal:
                next_times.append(torch.stack([
                    small_t[idx].float().mean() for idx in chunks
                ]))
        if next_groups:
            # ONE recursive call per hierarchy level, instead of one per
            # long group.  The recursion handles lengths > cap**2 as well.
            higher = self.forward_groups(
                next_groups, next_times if self.temporal else None
            )
            for j, owner in enumerate(next_owners):
                merged[owner] = higher[j]
        return torch.stack(merged)


class CCMedFM(nn.Module):
    def __init__(self, cfg:ModelConfig, biolord:np.ndarray | torch.Tensor):
        super().__init__()
        cfg.validate()
        self.cfg=cfg
        type_array=torch.as_tensor(np.asarray(biolord),dtype=torch.float32)
        if type_array.ndim!=2 or type_array.shape[0] != cfg.num_event_types+1:
            raise ValueError(f'type_embeddings shape must be [{cfg.num_event_types+1}, 768], got {tuple(type_array.shape)}')
        if type_array.shape[1]!=768: raise ValueError('Expected 768D BioLORD type embeddings')
        self.type_embedding=nn.Embedding.from_pretrained(type_array,freeze=not cfg.trainable_biolord,padding_idx=0)
        self.type_projection=nn.Sequential(nn.Linear(768,cfg.d_model),nn.LayerNorm(cfg.d_model))
        self.value_embedding=nn.Sequential(nn.Linear(2,cfg.d_model),nn.GELU(),nn.Linear(cfg.d_model,cfg.d_model))
        self.event_norm=nn.LayerNorm(cfg.d_model)
        self.time_embed=ElapsedTimeEmbedding(cfg.d_model)
        self.var_within=QueryAggregator(cfg,cfg.var_within_queries,cfg.var_within_layers,cfg.d_model,True)
        self.var_across=QueryAggregator(cfg,cfg.var_across_queries,cfg.var_across_layers,cfg.patient_dim,False)
        self.patch_within=QueryAggregator(cfg,cfg.patch_within_queries,cfg.patch_within_layers,cfg.d_model,False)
        self.patch_across=QueryAggregator(cfg,cfg.patch_across_queries,cfg.patch_across_layers,cfg.patient_dim,True)

    def event_features(self,ids:torch.Tensor,values:torch.Tensor) -> torch.Tensor:
        is_missing=values.eq(-4.0)
        numeric=values.masked_fill(is_missing,0.0)
        val=torch.stack([numeric,is_missing.float()],-1)
        return self.event_norm(self.type_projection(self.type_embedding(ids)) + self.value_embedding(val))

    def forward(self, stays:list[dict], keep_masks:Optional[list[torch.Tensor]]=None,
                return_branches:bool=False) -> torch.Tensor | tuple:
        """Encode both axes with batched event MLP and CPU-built sparse indices.

        The old code ran event_features separately for EVERY stay and performed
        boolean GPU indexing for EVERY variable and patch (CUDA synchronisation).
        Here ALL event features are encoded in one call, and all event gather
        indices are selected on CPU and moved in two packed transfers.
        The full event input, within-group order, and learned math are unchanged.
        """
        if not stays: raise ValueError('Empty stays batch')
        device=next(self.parameters()).device
        var_indices,var_lengths,var_owner=[],[],[]
        patch_indices,patch_lengths,patch_owner,patch_hours=[],[],[],[]
        offset=0
        for b,s in enumerate(stays):
            n=len(s['v_id'])
            if keep_masks is None:
                keep=np.ones(n,dtype=np.bool_)
            else:
                # make_two_views() already returns CPU masks. Never run a
                # variable-length CUDA boolean mask selection in a loop.
                keep=keep_masks[b].detach().cpu().numpy().astype(np.bool_,copy=False)
                if len(keep)!=n:raise ValueError('Bad event keep-mask length')
            vp=s['var_ptr'].tolist()
            for a,e in zip(vp[:-1],vp[1:]):
                if a==e:continue
                idx=np.flatnonzero(keep[a:e]).astype(np.int64)+a+offset
                if len(idx):
                    var_indices.append(idx)
                    var_lengths.append(len(idx));var_owner.append(b)
            pp=s['patch_ptr'].tolist()
            pe=s['patch_event_idx'].numpy()
            ph=s['patch_hour'].tolist()
            for g,(a,e) in enumerate(zip(pp[:-1],pp[1:])):
                if a==e:continue
                pidx=pe[a:e]
                idx=(pidx[keep[pidx]]+offset).astype(np.int64,copy=False)
                if len(idx):
                    patch_indices.append(idx)
                    patch_lengths.append(len(idx));patch_owner.append(b)
                    patch_hours.append(float(ph[g])+0.5)
            offset+=n
        if not var_indices or not patch_indices:
            raise ValueError('No events survived augmentation; keep at least one per stay')
        # Perform event-type/value/time projections ONCE per full patient batch.
        ids=torch.cat([s['v_id'] for s in stays]).to(device=device,dtype=torch.long)
        values=torch.cat([s['v_value'] for s in stays]).to(device=device,dtype=torch.float32)
        times=torch.cat([s['v_time'] for s in stays]).to(device=device,dtype=torch.float32)
        features=self.event_features(ids,values)
        timed_features=features+self.time_embed(times)
        vidx=torch.from_numpy(np.concatenate(var_indices)).to(device=device)
        pidx=torch.from_numpy(np.concatenate(patch_indices)).to(device=device)
        variable_x=list(timed_features.index_select(0,vidx).split(var_lengths))
        variable_t=list(times.index_select(0,vidx).split(var_lengths))
        patch_x=list(features.index_select(0,pidx).split(patch_lengths))
        var_tokens=self.var_within.forward_groups(variable_x,variable_t)
        patch_tokens=self.patch_within.forward_groups(patch_x)
        hour_tensor=torch.tensor(patch_hours,dtype=torch.float32,device=device)
        patch_tokens=patch_tokens+self.time_embed(hour_tensor)
        var_by_patient=[[] for _ in stays]
        patch_by_patient=[[] for _ in stays]
        hour_by_patient=[[] for _ in stays]
        for i,owner in enumerate(var_owner): var_by_patient[owner].append(var_tokens[i])
        for i,owner in enumerate(patch_owner):
            patch_by_patient[owner].append(patch_tokens[i])
            hour_by_patient[owner].append(hour_tensor[i])
        if any(not x for x in var_by_patient) or any(not x for x in patch_by_patient):
            raise ValueError('At least one event per patient required')
        zv=self.var_across.forward_groups([torch.stack(x) for x in var_by_patient])
        zt=self.patch_across.forward_groups(
            [torch.stack(x) for x in patch_by_patient],
            [torch.stack(x) for x in hour_by_patient])
        z=zv+zt
        return (z,zv,zt) if return_branches else z


class VICRegProjector(nn.Module):
    def __init__(self,cfg:ModelConfig):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(cfg.patient_dim,cfg.projector_hidden),
                                  nn.BatchNorm1d(cfg.projector_hidden),nn.ReLU(inplace=True),
                                  nn.Linear(cfg.projector_hidden,cfg.projector_dim))
    def forward(self,x): return self.layers(x)


def vicreg_loss(x:torch.Tensor,y:torch.Tensor,sim_weight:float=25.,var_weight:float=25.,cov_weight:float=1.):
    if x.shape!=y.shape or x.ndim!=2:raise ValueError('VICReg requires same-shape matrices [B,D]')
    b,d=x.shape
    if b<2:raise ValueError('VICReg requires batch size >= 2 (>=16 recommended)')
    sim=F.mse_loss(x,y)
    x=x.float();y=y.float()
    xs=x-x.mean(dim=0);ys=y-y.mean(dim=0)
    sx=torch.sqrt(xs.var(dim=0,unbiased=False)+1e-4)
    sy=torch.sqrt(ys.var(dim=0,unbiased=False)+1e-4)
    var=(F.relu(1-sx).mean()+F.relu(1-sy).mean())/2
    xc=xs.T@xs/(b-1);yc=ys.T@ys/(b-1)
    xc.fill_diagonal_(0);yc.fill_diagonal_(0)
    cov=(xc.square().sum()+yc.square().sum())/(2*d)
    return sim_weight*sim+var_weight*var+cov_weight*cov, {'invariance':sim.detach().item(),'variance':var.detach().item(),'covariance':cov.detach().item()}


def make_two_views(stays: list[dict], drop_rate: float = 0.1,
                   device: torch.device | str = 'cpu', *,
                   drop_rate_b: float | None = None,
                   preserve_types: bool = True,
                   return_stats: bool = False):
    """Two *independent* event-dropout views using a shared encoder.

    Parameters
    ----------
    drop_rate : View A probability of dropping each event.
    drop_rate_b : View B probability; defaults to View A (legacy compatible).
    preserve_types : Keep at least one observation from every observed Type in
        EACH view, so singleton clinical measurements cannot be erased.
    return_stats : If True, also return raw kept/total counts for logging.

    Masks are sampled on CPU to avoid expensive per-Type CUDA synchronization.
    The model moves masks to its own device during its forward pass. The original
    v_id/var_ptr/patch_event_idx arrays are never modified; one mask is shared
    across the two branches for the same view.
    """
    if drop_rate_b is None:
        drop_rate_b = drop_rate
    for r in (drop_rate, drop_rate_b):
        if not (0.0 <= r < 1.0):
            raise ValueError('Drop rates must be in [0, 1)')
    views = ([], [])
    kept = [0, 0]
    total = 0
    for stay in stays:
        n=len(stay['v_id'])
        if n<1:raise ValueError('Each stay must contain an observed event')
        total+=n
        if preserve_types:
            # CSR var_ptr defines contiguous nonempty ranges for each Type.
            # Prefix sums check *all* types at once; no per-Type torch.any().
            ptr=stay['var_ptr'].numpy().astype(np.int64,copy=False)
            starts=ptr[:-1]
            lens=np.diff(ptr)
            present=lens>0
        for j,rate in enumerate((drop_rate,drop_rate_b)):
            mask=torch.rand(n,device='cpu')>=rate
            mask_np=mask.numpy()  # shares CPU memory
            if preserve_types:
                counts=np.concatenate(([0],np.cumsum(mask_np,dtype=np.int64)))
                missing=np.flatnonzero(present & (counts[ptr[1:]]==counts[starts]))
                if len(missing):
                    u=torch.rand(len(missing),device='cpu').numpy()
                    loc=starts[missing]+np.floor(u*lens[missing]).astype(np.int64)
                    mask_np[loc]=True
            elif not bool(mask_np.any()):
                mask_np[int(torch.randint(n,(1,)).item())]=True
            kept[j]+=int(np.count_nonzero(mask_np))
            views[j].append(mask)

    if return_stats:
        return views[0], views[1], {'total': total,
                                   'kept_a': kept[0], 'kept_b': kept[1]}
    return views[0], views[1]
