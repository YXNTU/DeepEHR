#!/usr/bin/env python3
"""CCMedFM continuous-time probabilistic pretraining (one Encoder, one GMM head).

Smoke test: python train.py --smoke-test --device cpu
Pilot:      python train.py --epochs 100 --run-epochs 1 --max-shards 1 --max-samples 128
Resume:     rerun matching command without --fresh (checkpoint_last.pt is auto-resumed).
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import contextlib
import hashlib
import json
import random
import shutil
import time
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from model import CCMedFM,ModelConfig
from data import load_biolord,make_synthetic_stays
from forecasting import (ForecastOptions,ForecastStayStream,DistributionHead,
                         obs_type_ids,build_forecast_example,collate_forecast,
                         sample_hash,gmm_nll,type_patient_balanced_loss,predicted_mean,gmm_pit)

ROOT=Path(__file__).resolve().parent
METHOD='continuous_time_gmm'


def args_parser():
    p=argparse.ArgumentParser(description='CCMedFM continuous-time probabilistic SSL pretraining')
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'dataset')
    p.add_argument('--output-dir',type=Path,default=ROOT/'runs'/'foundation_forecasting')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke-test',action='store_true')
    p.add_argument('--export-only',action='store_true')
    p.add_argument('--checkpoint',type=Path,default=None)
    p.add_argument('--fresh',action='store_true',help='Archive old files and initialize a new model')
    p.add_argument('--require-resume',action='store_true')
    p.add_argument('--epochs',type=int,default=100,help='Total LR schedule length (must remain fixed when resuming cosine)')
    p.add_argument('--run-epochs',type=int,default=0,help='Run only next N epochs this call; 0=until total epochs')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--read-batch-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--lr-schedule',choices=['cosine','constant'],default='cosine')
    p.add_argument('--lr-warmup-epochs',type=int,default=5)
    p.add_argument('--min-lr-ratio',type=float,default=.1)
    p.add_argument('--grad-clip',type=float,default=1.0)
    p.add_argument('--amp',action='store_true')
    p.add_argument('--log-every',type=int,default=0,help='0=disable frequent per-step logs (recommended); >0=legacy periodic logs')
    p.add_argument('--progress-log-patients',type=int,default=190000,
                   help='Emit at most one epoch progress line after this many training patients; 0=off. Limited pilots automatically use half their configured samples/steps.')
    p.add_argument('--max-steps-per-epoch',type=int,default=0)
    p.add_argument('--max-shards',type=int,default=0)
    p.add_argument('--max-samples',type=int,default=0,help='Max eligible TRAIN stays per epoch after query sampling')
    p.add_argument('--allow-data-limits-change',action='store_true')
    p.add_argument('--pretrain-split',choices=['all','train'],default='all',help='all = original train+test (transductive SSL); train = strict inductive')
    p.add_argument('--val-fraction',type=float,default=.02,help='Patient-level SSL validation holdout, independent of EHR train/test')
    p.add_argument('--val-max-samples',type=int,default=1024,help='0 = all held-out eligible patients')
    p.add_argument('--val-every',type=int,default=1)
    p.add_argument('--eval-before-training',action='store_true',help='Log held-out epoch-0 random-initialized baseline')
    p.add_argument('--min-cutoff',type=float,default=8.0)
    p.add_argument('--max-cutoff',type=float,default=40.0)
    p.add_argument('--queries-per-stay',type=int,default=24)
    p.add_argument('--types-per-stay',type=int,default=8)
    p.add_argument('--near-h',type=float,default=4.0)
    p.add_argument('--mid-h',type=float,default=12.0)
    p.add_argument('--max-horizon',type=float,default=0.0,help='0 = any time after cutoff up to 48h')
    p.add_argument('--cutoff-attempts',type=int,default=4)
    p.add_argument('--gmm-components',type=int,default=3)
    p.add_argument('--gmm-hidden',type=int,default=384)
    p.add_argument('--gmm-min-std',type=float,default=.05)
    p.add_argument('--no-clip-aware',action='store_true',help='Ablation: ordinary density at clipped +/-3 instead of censored likelihood')
    # Original encoder configuration: keep all architecture defaults identical.
    for name,default in [('var-within-queries',4),('var-across-queries',4),
                         ('patch-within-queries',4),('patch-across-queries',4),
                         ('var-within-layers',3),('var-across-layers',3),
                         ('patch-within-layers',3),('patch-across-layers',3),
                         ('d-model',192),('patient-dim',768),('num-heads',6),
                         ('ff-multiplier',3),('max-group-events',128),
                         ('groups-per-batch',384),('rope-position-dims',12),('rope-time-dims',20)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--dropout',type=float,default=0.)
    p.add_argument('--trainable-biolord',action='store_true')
    # Original exporter compatibility
    p.add_argument('--export-format',choices=['npy','parquet','both'],default='npy')
    p.add_argument('--export-splits',choices=['both','train','test'],default='both')
    p.add_argument('--export-batch-size',type=int,default=16)
    p.add_argument('--export-shard-size',type=int,default=2048)
    p.add_argument('--max-export-samples',type=int,default=0)
    return p.parse_args()


def make_cfg(a):
    return ModelConfig(d_model=a.d_model,patient_dim=a.patient_dim,num_heads=a.num_heads,
        ff_multiplier=a.ff_multiplier,dropout=a.dropout,
        var_within_queries=a.var_within_queries,var_across_queries=a.var_across_queries,
        patch_within_queries=a.patch_within_queries,patch_across_queries=a.patch_across_queries,
        var_within_layers=a.var_within_layers,var_across_layers=a.var_across_layers,
        patch_within_layers=a.patch_within_layers,patch_across_layers=a.patch_across_layers,
        max_group_events=a.max_group_events,groups_per_batch=a.groups_per_batch,
        rope_position_dims=a.rope_position_dims,rope_time_dims=a.rope_time_dims,
        trainable_biolord=a.trainable_biolord)


def forecast_opts(a):
    return ForecastOptions(min_cutoff=a.min_cutoff,max_cutoff=a.max_cutoff,
        queries_per_stay=a.queries_per_stay,types_per_stay=a.types_per_stay,
        near_h=a.near_h,mid_h=a.mid_h,max_horizon=a.max_horizon,
        cutoff_attempts=a.cutoff_attempts)


def method_options(a,obs_ids):
    return {'forecast':asdict(forecast_opts(a)),'obs_ids':[int(i) for i in obs_ids],
            'head':{'components':a.gmm_components,'hidden':a.gmm_hidden,'min_std':a.gmm_min_std},
            'clip_aware':not a.no_clip_aware,'source_split':a.pretrain_split,
            'val_fraction':a.val_fraction,'seed':a.seed}


def lr_options(a):
    if a.lr <= 0 or not 0 < a.min_lr_ratio <= 1 or a.lr_warmup_epochs < 0 or a.epochs < 1:
        raise ValueError('Invalid LR schedule: lr>0, 0<min_lr_ratio<=1, epochs>=1, warmup>=0')
    return {'schedule':a.lr_schedule,'base_lr':a.lr,
            'warmup_epochs':min(a.lr_warmup_epochs,a.epochs) if a.lr_schedule=='cosine' else 0,
            'min_lr_ratio':a.min_lr_ratio if a.lr_schedule=='cosine' else 1.,
            'planned_epochs':a.epochs if a.lr_schedule=='cosine' else None}


def lr_at_epoch(epoch,opts):
    peak=opts['base_lr']
    if opts['schedule']=='constant':return peak
    warm=opts['warmup_epochs'];total=opts['planned_epochs']
    if warm and epoch<=warm:return peak*epoch/warm
    progress=(epoch-warm)/max(1,total-warm) if warm else (epoch-1)/max(1,total-1)
    progress=max(0.,min(1.,progress))
    return float(peak*(opts['min_lr_ratio']+(1-opts['min_lr_ratio'])*.5*(1+np.cos(np.pi*progress))))


def device_of(a):
    if a.device=='auto':return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    return torch.device(a.device)


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),
            'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    if not state:return
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and state.get('cuda') is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def log(path,message):
    print(message,flush=True)
    with path.open('a',encoding='utf-8') as f:
        f.write(f'[{datetime.now(timezone.utc).isoformat(timespec="seconds")}] {message}\n')


def jsonl(path,obj):
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(obj,ensure_ascii=False)+'\n')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def archive_run(folder):
    names=('checkpoint_last.pt','train.log','train_steps.jsonl','train_metrics.jsonl',
           'val_metrics.jsonl','train_runs.jsonl','train_config.json','model_config.json',
           'method_config.json','val_type_metrics.csv','val_db_metrics.csv',
           'val_horizon_metrics.csv','validation','eval_metrics.jsonl',
           'input_embeddings_sha256.txt','embeddings')
    exist=[folder/name for name in names if (folder/name).exists()]
    if not exist:return None
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest=folder/'history'/stamp
    counter=0
    while dest.exists():
        counter+=1;dest=folder/'history'/f'{stamp}_{counter}'
    dest.mkdir(parents=True)
    for item in exist:shutil.move(str(item),str(dest/item.name))
    return dest


def save_ckpt(path,encoder,head,optimizer,scaler,cfg,method_cfg,lr_cfg,
              dataset_sha,epoch,global_step,limits):
    state={'method':METHOD,'encoder':encoder.state_dict(),'head':head.state_dict(),
           'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
           'model_config':asdict(cfg),'method_config':method_cfg,'lr_config':lr_cfg,
           'dataset_sha256':dataset_sha,'epoch':epoch,'global_step':global_step,
           'data_limits':limits,'rng_state':rng_state()}
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp);tmp.replace(path)


def load_encoder(path,biolord,device):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('method') != METHOD:
        raise ValueError(f'Checkpoint method={state.get("method")!r}, expected {METHOD!r}. '
                         'Do not mix old VICReg and new forecasting checkpoints.')
    cfg=ModelConfig(**state['model_config'])
    model=CCMedFM(cfg,biolord).to(device)
    model.load_state_dict(state['encoder'],strict=True)
    return model,cfg


def export_embeddings(model,cfg,a):
    from embedding_export import export_embeddings as do_export
    return do_export(model,cfg,a)


def make_loader(a,obs_ids,opt,epoch:int,validation:bool=False):
    ds=ForecastStayStream(a.dataset_dir,obs_ids,opt,seed=a.seed,epoch=epoch,
        validation=validation,val_fraction=a.val_fraction,source_split=a.pretrain_split,
        max_shards=a.max_shards,
        max_samples=a.val_max_samples if validation else a.max_samples,
        read_batch_size=a.read_batch_size)
    gen=torch.Generator().manual_seed(a.seed+123456+(0 if validation else epoch))
    return DataLoader(ds,batch_size=a.batch_size,num_workers=a.num_workers,
                      collate_fn=collate_forecast,drop_last=False,generator=gen)


def forward_step(encoder,head,batch,device,clip_aware):
    z=encoder(batch['history'])
    patient=batch['patient'].to(device,non_blocking=True)
    types=batch['type_id'].to(device,non_blocking=True)
    time_pos=batch['time'].to(device,non_blocking=True)
    cutoff=batch['cutoff'].to(device,non_blocking=True)
    target=batch['value'].to(device,non_blocking=True)
    logpi,means,std=head(z,encoder.type_embedding.weight,types,patient,cutoff,time_pos)
    nll=gmm_nll(logpi,means,std,target,clip_aware=clip_aware)
    if not torch.isfinite(nll).all():
        raise FloatingPointError('Nonfinite forecast NLL; inspect GMM head / input target values')
    loss=type_patient_balanced_loss(nll,patient,types,len(batch['history']))
    return loss, {'nll':nll,'logpi':logpi,'means':means,'std':std,'patient':patient,
                  'types':types,'future':time_pos,'cutoff':cutoff,'target':target}


def train_one_epoch(a,encoder,head,optim,scaler,obs_ids,opt,device,epoch,steps,log_path):
    encoder.train();head.train()
    loader=make_loader(a,obs_ids,opt,epoch)
    tic=time.perf_counter()
    n=0;nquery=0;nevents=0;ns=0;loss_weighted=0.;sum_abs=0.;baseline_abs=0.;baseline_n=0
    band_counts=[0,0,0]
    # Exactly one mid-epoch progress entry, without pre-counting the streamed Parquet rows.
    # Full HarmoICU: 190,000 is near halfway through the ~389k eligible training stays.
    # For limited pilots, move the marker to half of the configured patient/step cap.
    progress_target=a.progress_log_patients
    if progress_target:
        if a.max_samples:
            progress_target=min(progress_target,max(1,(a.max_samples+1)//2))
        if a.max_steps_per_epoch:
            progress_target=min(progress_target,max(1,(a.max_steps_per_epoch*a.batch_size+1)//2))
    progress_logged=False
    amp=a.amp and device.type=='cuda'
    params=[p for p in list(encoder.parameters())+list(head.parameters()) if p.requires_grad]
    for i,b in enumerate(loader):
        if a.max_steps_per_epoch and i>=a.max_steps_per_epoch:break
        B=len(b['history']);Q=len(b['value'])
        optimizer_zero_start=time.perf_counter()
        optim.zero_grad(set_to_none=True)
        ctx=torch.autocast(device_type='cuda',dtype=torch.float16) if amp else contextlib.nullcontext()
        with ctx:loss,details=forward_step(encoder,head,b,device,not a.no_clip_aware)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite balanced loss')
        scaler.scale(loss).backward();scaler.unscale_(optim)
        nn.utils.clip_grad_norm_(params,a.grad_clip)
        scaler.step(optim);scaler.update()
        steps+=1;ns+=1;n+=B;nquery+=Q;nevents+=b['events_in_history']
        loss_weighted+=float(loss.detach().item())*B
        with torch.no_grad():
            # Evaluate simple point-prediction proxies on these same training queries.
            # Validation carries the main evaluation; avoid expensive transfer here.
            pred=predicted_mean(details['logpi'],details['means'])
            sum_abs+=float((pred-details['target']).abs().sum().item())
        lag=b['time']-b['cutoff'][b['patient']]
        bc=np.bincount(np.searchsorted([a.near_h,a.mid_h],lag.numpy()),minlength=3)
        band_counts=[x+int(y) for x,y in zip(band_counts,bc)]
        # Default: one middle progress line; legacy per-step logging is opt-in only.
        progress_due=bool(progress_target and not progress_logged and n>=progress_target)
        periodic_due=bool(a.log_every and (i==0 or (i+1)%a.log_every==0))
        if progress_due or periodic_due:
            if progress_due:progress_logged=True
            elapsed=time.perf_counter()-tic
            tag='[PROGRESS]' if progress_due else '[STEP]'
            log(log_path,f'{tag} epoch={epoch+1} step={i+1} global_step={steps} '
                f'balanced_nll={loss.item():.5f} point_MAE={sum_abs/max(nquery,1):.4f} '
                f'patients={n} queries={nquery} samples/s={n/max(elapsed,1e-6):.2f} '
                f'elapsed={elapsed:.1f}s')
            jsonl(a.output_dir/'train_steps.jsonl',{'epoch':epoch+1,'step':i+1,
                'global_step':steps,'loss':float(loss.item()),'patients_seen':n,
                'queries_seen':nquery,'elapsed_seconds':elapsed})
    if not n:raise RuntimeError('No eligible samples: check cutoff range, numeric OBS, dataset limits')
    stream_stats={'source_stays_examined':getattr(loader.dataset,'total_examined',None),
                  'source_stays_skipped':getattr(loader.dataset,'total_skipped',None)}
    elapsed=time.perf_counter()-tic
    metrics={'epoch':epoch+1,'global_step':steps,'mean_train_loss':loss_weighted/n,
        'train_point_mae':sum_abs/max(nquery,1),'patients':n,'queries':nquery,
        'mean_queries_per_stay':nquery/n,'historical_events':nevents,
        'mean_history_events':nevents/n,'train_lag_counts':band_counts,
        'train_lag_thresholds_h':[a.near_h,a.mid_h],
        'seconds':elapsed,'samples_per_second':n/elapsed,'queries_per_second':nquery/elapsed,
        'training_scope':a.pretrain_split,'validation_holdout_fraction':a.val_fraction,
        **stream_stats}
    return metrics,steps


def _aggregator():
    return defaultdict(lambda:[0.,0.,0.,0.,0]) # sum NLL, abs error, abs persistence, n persistence, count


def _write_detail(path,report,epoch):
    import csv
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['epoch','group','query_count','query_mean_nll','value_mae',
                         'persistence_count','persistence_mae'])
        for group,(nll,mae,persist,pn,n) in sorted(report.items(),key=lambda x:str(x[0])):
            writer.writerow([epoch,group,n,nll/n if n else '',mae/n if n else '',
                             pn,persist/pn if pn else ''])


def evaluate_model(a,encoder,head,obs_ids,opt,device,epoch,detail:bool=True):
    """Deterministic patient-level holdout. Report NLL and forecast skill vs last value."""
    encoder.eval();head.eval()
    loader=make_loader(a,obs_ids,opt,0,validation=True)
    per_type=_aggregator();per_db=_aggregator();per_lag=_aggregator()
    patient_loss=0.;patient_count=0;queries=0;absolute=0.;squared=0.;baseline_total=0.;baseline_count=0
    pit_bins=np.zeros(10,dtype=np.int64)
    pit80=0;pit90=0
    model_nll_on_base=0.;base_nll_total=0.
    clip_rng=torch.Generator(device=device).manual_seed(71001)
    model_abs_on_baseline=0.
    clipped=0; finite=0
    tic=time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            with (torch.autocast(device_type='cuda',dtype=torch.float16)
                  if a.amp and device.type=='cuda' else contextlib.nullcontext()):
                loss,p=forward_step(encoder,head,batch,device,not a.no_clip_aware)
            B=len(batch['history'])
            patient_loss+=float(loss.item())*B;patient_count+=B
            actual=p['target'].float()
            mean=predicted_mean(p['logpi'],p['means'])
            ae=(mean-actual).abs().float().cpu().numpy()
            nll=p['nll'].float().cpu().numpy()
            pit=gmm_pit(p['logpi'],p['means'],p['std'],actual,
                        clip_aware=not a.no_clip_aware,
                        random_u=torch.rand(actual.shape,device=device,generator=clip_rng)).cpu().numpy()
            pit_bins+=np.histogram(pit,bins=np.linspace(0,1,11))[0]
            pit80+=int(((pit>=.10)&(pit<=.90)).sum())
            pit90+=int(((pit>=.05)&(pit<=.95)).sum())
            targets=actual.cpu().numpy()
            clipped+=int(np.sum(np.abs(targets)>=3.0-1e-5))
            lag=(batch['time']-batch['cutoff'][batch['patient']]).numpy()
            bands=np.searchsorted([a.near_h,a.mid_h],lag)
            persistence=batch['baseline'].numpy()
            # Naive Gaussian persistence distribution with fixed sigma=1.0
            # in the existing normalized value space; not a learned baseline.
            base_present=np.isfinite(persistence)
            per_base_nll=np.full(len(persistence),np.nan,dtype=np.float32)
            if base_present.any():
                base=torch.from_numpy(persistence[base_present]).to(device=device,dtype=torch.float32)
                base_y=actual[torch.from_numpy(base_present).to(device)]
                per_base_nll[base_present]=gmm_nll(
                    torch.zeros((len(base),1),device=device),base[:,None],
                    torch.ones((len(base),1),device=device),base_y,
                    clip_aware=not a.no_clip_aware).cpu().numpy()
            ids=batch['type_id'].numpy()
            owners=batch['patient'].numpy()
            dbs=batch['db']
            for q in range(len(ids)):
                finite+=1
                base=float(abs(persistence[q]-targets[q])) if np.isfinite(persistence[q]) else None
                for mapping,key in ((per_type,int(ids[q])),(per_db,dbs[int(owners[q])]),
                                    (per_lag,['short','mid','long'][int(bands[q])])):
                    stats=mapping[key]
                    stats[0]+=float(nll[q]);stats[1]+=float(ae[q]);stats[4]+=1
                    if base is not None:stats[2]+=base;stats[3]+=1
                if base is not None:
                    baseline_total+=base;baseline_count+=1
                    model_abs_on_baseline+=float(ae[q])
                    base_nll_total+=float(per_base_nll[q]);model_nll_on_base+=float(nll[q])
            queries+=len(ids);absolute+=float(ae.sum());squared+=float(np.square(ae).sum())
    if patient_count==0:
        raise RuntimeError('No eligible validation samples; increase max_shards or val_fraction, or set --val-fraction 0 to disable')
    record={'epoch':epoch,'val_balanced_nll':patient_loss/patient_count,
            'val_point_mae':absolute/queries,'val_point_rmse':math_sqrt(squared/queries),
            'val_persistence_mae':baseline_total/baseline_count if baseline_count else None,
            'val_persistence_count':baseline_count,
            'val_model_mae_on_persistence_subset':model_abs_on_baseline/baseline_count if baseline_count else None,
            'val_mae_skill_vs_persistence':(1.-model_abs_on_baseline/baseline_total) if baseline_total>0 else None,
            'val_persistence_gaussian_nll_sigma1':base_nll_total/baseline_count if baseline_count else None,
            'val_model_nll_on_persistence_subset':model_nll_on_base/baseline_count if baseline_count else None,
            'val_patients':patient_count,
            'val_queries':queries,'val_clip_rate':clipped/queries,
            'val_pit_histogram_10_bins':pit_bins.tolist(),
            'val_randomized_pit_central80_rate':pit80/queries,
            'val_randomized_pit_central90_rate':pit90/queries,
            'val_seconds':time.perf_counter()-tic,
            'val_max_samples':a.val_max_samples,
            'val_note':'PIT uses seeded randomization for clipped boundary point masses; target central80/90 coverage ~0.8/0.9 if calibrated.'}
    if detail:
        detail_dir=a.output_dir/'validation'/f'epoch_{epoch:04d}'
        _write_detail(detail_dir/'val_type_metrics.csv',per_type,epoch)
        _write_detail(detail_dir/'val_db_metrics.csv',per_db,epoch)
        _write_detail(detail_dir/'val_horizon_metrics.csv',per_lag,epoch)
        _write_detail(a.output_dir/'val_type_metrics.csv',per_type,epoch)
        _write_detail(a.output_dir/'val_db_metrics.csv',per_db,epoch)
        _write_detail(a.output_dir/'val_horizon_metrics.csv',per_lag,epoch)
    return record


def math_sqrt(x):return float(np.sqrt(x))


def smoke_test(a):
    print('[SMOKE TEST] synthetic stays, no Parquet required',flush=True)
    torch.set_num_threads(2)
    device=device_of(a)
    rng=np.random.default_rng(71)
    embed=rng.normal(size=(227,768)).astype(np.float32);embed[0]=0.
    cfg=make_cfg(a);cfg.validate()
    opt=forecast_opts(a);opt.validate()
    model=CCMedFM(cfg,embed).to(device)
    head=DistributionHead(cfg.patient_dim,n_components=a.gmm_components,hidden=a.gmm_hidden,
                          min_std=a.gmm_min_std).to(device)
    data=make_synthetic_stays(n=6)
    mask=np.zeros(227,dtype=bool);mask[[1,2,3,4,5]]=True
    examples=[]
    # Synthetic sparse samples: generate until a viable random history/future split.
    for j,s in enumerate(data):
        ex=build_forecast_example(s,mask,np.random.default_rng(100+j),opt)
        if ex is not None:examples.append(ex)
    if len(examples)<2:raise AssertionError('Too few synthetic pairs for smoke test')
    batch=collate_forecast(examples)
    optm=torch.optim.AdamW([p for p in list(model.parameters())+list(head.parameters()) if p.requires_grad],lr=1e-4)
    loss,p=forward_step(model,head,batch,device,clip_aware=not a.no_clip_aware)
    optm.zero_grad();loss.backward()
    for name,param in [('within-variable Query',model.var_within.queries),
                       ('across-variable Query',model.var_across.queries),
                       ('within-patch Query',model.patch_within.queries),
                       ('across-patch Query',model.patch_across.queries),
                       ('distribution Head',head.net[-1].weight)]:
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise AssertionError(f'Missing/nonfinite gradient: {name}')
    optm.step()
    assert torch.isfinite(loss) and p['nll'].shape[0]==len(batch['value'])
    a.output_dir.mkdir(parents=True,exist_ok=True)
    out=a.output_dir/'smoke_test'
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        model.eval();z=model([ex['history'] for ex in examples]);assert z.shape==(len(examples),cfg.patient_dim)
    torch.save({'method':METHOD,'encoder':model.state_dict(),'head':head.state_dict(),
                'model_config':asdict(cfg),'epoch':0},out/'smoke_checkpoint.pt')
    print(f'[SMOKE PASS] examples={len(examples)} queries={len(batch["value"])} '
          f'loss={loss.item():.5f} shape={tuple(z.shape)} checkpoint={out/"smoke_checkpoint.pt"}',flush=True)


def main():
    a=args_parser();set_seed(a.seed)
    device=device_of(a)
    if a.smoke_test:smoke_test(a);return
    if a.fresh and (a.checkpoint or a.require_resume):
        raise ValueError('--fresh incompatible with --checkpoint/--require-resume')
    if a.run_epochs<0 or a.max_samples<0 or a.max_shards<0 or a.val_max_samples<0:
        raise ValueError('Negative limits not allowed')
    if a.batch_size<1 or a.num_workers<0 or a.log_every<0 or a.progress_log_patients<0 or a.val_every<1:
        raise ValueError('batch-size>=1, num-workers>=0, log-every>=0, progress-log-patients>=0, val-every>=1 required')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    biolord=load_biolord(a.dataset_dir)
    if a.export_only:
        path=a.checkpoint or (a.output_dir/'checkpoint_last.pt')
        if not path.is_file():raise FileNotFoundError(path)
        model,cfg=load_encoder(path,biolord,device)
        a.checkpoint=path
        export_embeddings(model,cfg,a)
        return
    opt=forecast_opts(a);opt.validate()
    obs_ids=obs_type_ids(a.dataset_dir)
    headcfg=method_options(a,obs_ids)
    lr_cfg=lr_options(a)
    cfg=make_cfg(a);cfg.validate()
    dataset_sha={'type_embeddings.npy':sha256(a.dataset_dir/'type_embeddings.npy'),
                 'event_types.csv':sha256(a.dataset_dir/'event_types.csv')}
    output=a.output_dir
    path=a.checkpoint or output/'checkpoint_last.pt'
    if a.fresh:
        dest=archive_run(output)
        if dest:print(f'[FRESH] Archived previous run files to {dest}',flush=True)
    resume=path.is_file() and not a.fresh
    if a.require_resume and not resume:raise FileNotFoundError(path)
    saved=None
    if resume:
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if saved.get('method')!=METHOD:
            raise ValueError('Old checkpoint is NOT continuous_time_gmm. Use a separate run directory; '
                             'old VICReg optimizer/projector cannot resume as forecasting.')
        oldcfg=saved['model_config']
        change={k:(oldcfg.get(k),v) for k,v in asdict(cfg).items()
                if oldcfg.get(k)!=v and k!='groups_per_batch'}
        if change:raise ValueError(f'Encoder architecture changed: {change}')
        if saved.get('method_config')!=headcfg:
            raise ValueError('Sampling/head/split configuration differs from checkpoint: '
                             f'old={saved.get("method_config")} now={headcfg}. Use new output directory or --fresh.')
        if saved.get('lr_config')!=lr_cfg:
            raise ValueError('LR schedule differs from checkpoint; for short pilots use '
                             '--epochs 100 --run-epochs 1; keep --epochs fixed on resume.')
        if saved.get('dataset_sha256')!=dataset_sha:
            raise ValueError('Dataset dictionary or BioLORD embeddings changed since checkpoint')
        oldlimits=saved.get('data_limits',{})
        currentlimits={'max_shards':a.max_shards,'max_samples':a.max_samples,
                       'max_steps_per_epoch':a.max_steps_per_epoch}
        if oldlimits!=currentlimits and not a.allow_data_limits_change:
            raise ValueError(f'Data limits changed from {oldlimits} to {currentlimits}. '
                             'Use a separate run directory or --allow-data-limits-change.')
    model=CCMedFM(cfg,biolord).to(device)
    head=DistributionHead(cfg.patient_dim,n_components=a.gmm_components,
                          hidden=a.gmm_hidden,min_std=a.gmm_min_std).to(device)
    params=[p for p in list(model.parameters())+list(head.parameters()) if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=a.lr,weight_decay=a.weight_decay)
    amp=a.amp and device.type=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    start_epoch=0;steps=0
    if resume:
        model.load_state_dict(saved['encoder'],strict=True)
        head.load_state_dict(saved['head'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        if saved.get('scaler') is not None and amp:scaler.load_state_dict(saved['scaler'])
        restore_rng(saved.get('rng_state'))
        start_epoch=int(saved.get('epoch',0));steps=int(saved.get('global_step',0))
        del saved
    log_path=output/'train.log'
    (output/'model_config.json').write_text(json.dumps(asdict(cfg),indent=2),encoding='utf-8')
    (output/'method_config.json').write_text(json.dumps(headcfg,indent=2),encoding='utf-8')
    config={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(a).items()}
    (output/'train_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (output/'input_embeddings_sha256.txt').write_text(dataset_sha['type_embeddings.npy']+'\n',encoding='utf-8')
    jsonl(output/'train_runs.jsonl',{'started_at_utc':datetime.now(timezone.utc).isoformat(),
        'mode':'resume' if resume else 'new','start_epoch':start_epoch,
        'global_step':steps,'arguments':config})
    log(log_path,f'[{"RESUME" if resume else "NEW"}] method={METHOD} device={device} '
        f'obs_types={len(obs_ids)} start_epoch={start_epoch} scope={a.pretrain_split} '
        f'val_holdout={a.val_fraction:.2%} AMP={amp}')
    if a.pretrain_split=='all':
        log(log_path,'[DISCLOSURE] SSL input includes original downstream split=1 stays; '
            'transductive representation training (subject to configured SSL validation holdout).' )
    if a.val_fraction==0:
        log(log_path,'[WARNING] No independent patient-level SSL validation. Use only for final full-data fit.')
    log(log_path,'[CONFIG] '+json.dumps({'forecast':asdict(opt),'head':headcfg['head'],
           'lr':lr_cfg},ensure_ascii=False))
    if not resume and a.eval_before_training and a.val_fraction>0:
        v0=evaluate_model(a,model,head,obs_ids,opt,device,0)
        jsonl(output/'val_metrics.jsonl',v0)
        log(log_path,f'[VAL Epoch 0: UNTRAINED] NLL={v0["val_balanced_nll"]:.5f} '
            f'MAE={v0["val_point_mae"]:.4f}; diagnostic random-initialization baseline')
    if start_epoch>=a.epochs:
        log(log_path,f'[NO TRAINING] checkpoint completed {start_epoch} epochs; '
            f'planned --epochs={a.epochs}.')
        return
    last=min(a.epochs,start_epoch+a.run_epochs) if a.run_epochs else a.epochs
    limits={'max_shards':a.max_shards,'max_samples':a.max_samples,
            'max_steps_per_epoch':a.max_steps_per_epoch}
    for epoch in range(start_epoch,last):
        lr=lr_at_epoch(epoch+1,lr_cfg)
        for group in optimizer.param_groups:group['lr']=lr;group['weight_decay']=a.weight_decay
        log(log_path,f'[EPOCH {epoch+1}/{a.epochs}] learning_rate={lr:.8g}')
        train,steps=train_one_epoch(a,model,head,optimizer,scaler,obs_ids,opt,
                                   device,epoch,steps,log_path)
        train['lr']=lr
        jsonl(output/'train_metrics.jsonl',train)
        log(log_path,f'Epoch {epoch+1} train complete: balanced NLL={train["mean_train_loss"]:.5f} '
            f'point MAE={train["train_point_mae"]:.4f} '
            f'patients={train["patients"]} queries={train["queries"]} '
            f'samples/s={train["samples_per_second"]:.2f}')
        if a.val_fraction>0 and (epoch+1)%a.val_every==0:
            val=evaluate_model(a,model,head,obs_ids,opt,device,epoch+1)
            jsonl(output/'val_metrics.jsonl',val)
            log(log_path,f'[VAL Epoch {epoch+1}] balanced NLL={val["val_balanced_nll"]:.5f} '
                f'point MAE={val["val_point_mae"]:.4f} '
                f'persistence MAE={val["val_persistence_mae"]} '
                f'patients={val["val_patients"]} queries={val["val_queries"]} '
                f'clip_rate={val["val_clip_rate"]:.3f}')
        save_ckpt(output/'checkpoint_last.pt',model,head,optimizer,scaler,cfg,headcfg,
                  lr_cfg,dataset_sha,epoch+1,steps,limits)
        log(log_path,f'[CHECKPOINT] Epoch {epoch+1}/{a.epochs} checkpoint saved')
    if last<a.epochs:
        log(log_path,f'[PAUSED] Completed {last}/{a.epochs}; rerun same configuration to resume.')


if __name__=='__main__':main()
