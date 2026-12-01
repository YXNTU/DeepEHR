#!/usr/bin/env python3
"""Regression suite for dynamic future-query forecasting.

Can run on CPU without pyarrow or the real dataset:
    python test_forecasting.py
GPU architecture smoke:
    python train.py --smoke-test --device cuda
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from data import prepare_stay,make_synthetic_stays
from forecasting import (ForecastOptions,trim_history,build_forecast_example,
    sample_future_queries,sample_hash,ForecastStayStream,gmm_nll,
    type_patient_balanced_loss,DistributionHead,collate_forecast)
from model import CCMedFM, ModelConfig
from model_reference import CCMedFM as ReferenceCCMedFM


def check(statement,msg):
    if not bool(statement):raise AssertionError(msg)


def case_stay():
    rng=np.random.default_rng(9)
    # Type 1 high frequency, Type 2 sparse, Type 3 rare.
    ids=np.r_[np.full(600,1),np.full(15,2),np.full(7,3)]
    times=np.r_[np.linspace(0.1,47.9,600),np.linspace(1.1,47.1,15),
                np.linspace(4.2,46.2,7)].astype(np.float32)
    values=rng.normal(size=len(ids)).astype(np.float32)
    values[0]=-4
    varids=np.array([1,2,3]);varptr=np.array([0,600,615,622])
    hours=np.floor(times).astype(np.int64)
    patch_hour=np.unique(hours)
    patch_idx=np.concatenate([np.flatnonzero(hours==h) for h in patch_hour])
    patch_ptr=np.r_[0,np.cumsum([np.sum(hours==h) for h in patch_hour])]
    return prepare_stay({'sample_id':1101,'split':0,'source_db':'SYNTH',
      'v_id':ids,'v_time':times,'v_value':values,'var_ids':varids,'var_ptr':varptr,
      'patch_hour':patch_hour,'patch_ptr':patch_ptr,'patch_event_idx':patch_idx})


def test_sampling():
    print('[1] Historical crop and balanced future Type/lag queries',flush=True)
    stay=case_stay();t=16.5
    hist=trim_history(stay,t)
    check(hist is not None,'No historical crop')
    check(bool((hist['v_time'] < t).all()),'Future event leaked into history')
    check(len(hist['v_time'])<len(stay['v_time']),'No event removed by history trim')
    # Original prepare_stay validator also checks patch hour/index compatibility.
    prepare_stay(hist)
    mask=np.zeros(227,dtype=bool);mask[[1,2,3]]=True
    opts=ForecastOptions(queries_per_stay=24,types_per_stay=8)
    q=sample_future_queries(stay,t,mask,np.random.default_rng(5),opts)
    check(q is not None,'No future labels')
    check(bool((q['times'] > t).all()),'Query time <= cutoff')
    check(bool((q['values']!=-4).all()),'Missing value entered target')
    count=Counter(q['ids'].tolist())
    check(set(count)=={1,2,3},f'Not covering rare types: {count}')
    check(max(count.values()) <= 8,f'High frequency Type dominated sampling: {count}')
    ex=build_forecast_example(stay,mask,np.random.default_rng(55),opts)
    check(ex is not None,'No dynamic example')
    check(bool((ex['history']['v_time']<ex['queries']['cutoff']).all()),'Future leaked')
    print('    PASS types:',dict(count),'historical events:',len(hist['v_id']),flush=True)


def test_distribution():
    print('[2] GMM clipping-aware NLL and Type/patient reduction',flush=True)
    torch.manual_seed(42)
    p=torch.randn(8,3,requires_grad=True)
    m=torch.randn(8,3,requires_grad=True)
    s=torch.rand(8,3,requires_grad=True)
    target=torch.tensor([-3.,-2.,-1.,0.,.5,1.,2.,3.])
    logpi=torch.log_softmax(p,dim=-1)
    nll=gmm_nll(logpi,m,s,target,clip_aware=True)
    loss=type_patient_balanced_loss(nll,torch.tensor([0,0,0,0,1,1,1,1]),
                                     torch.tensor([1,1,2,2,1,1,1,2]),2)
    loss.backward()
    check(torch.isfinite(loss),'Loss is not finite')
    for name,x in [('mixture logits',p),('means',m),('std',s)]:
        check(x.grad is not None and torch.isfinite(x.grad).all(),f'Bad gradients: {name}')
    print('    PASS NLL:',float(loss.item()),flush=True)


def test_encoder_unchanged():
    print('[3] Encoder output exactly matches uploaded reference implementation',flush=True)
    torch.manual_seed(12)
    e=np.random.default_rng(21).normal(size=(227,768)).astype(np.float32);e[0]=0
    cfg=ModelConfig(d_model=48,patient_dim=192,num_heads=4,
                    rope_position_dims=4,rope_time_dims=8,max_group_events=6,
                    groups_per_batch=8,var_within_layers=1,var_across_layers=1,
                    patch_within_layers=1,patch_across_layers=1)
    fast=CCMedFM(cfg,e)
    old=ReferenceCCMedFM(cfg,e)
    old.load_state_dict(fast.state_dict())
    rows=make_synthetic_stays(4)
    with torch.no_grad():
        a=fast(rows);b=old(rows)
    check(torch.allclose(a,b,atol=5e-4,rtol=5e-4),'Encoder changed!')
    print('    PASS max difference:',float((a-b).abs().max()),flush=True)


def test_train_resume_in_memory():
    print('[4] Full new trainer: 2-call resume, holdout, logs, optimizer state',flush=True)
    import forecasting,train
    allrows=make_synthetic_stays(48,seed=317)
    # A cheap in-memory row stream with exactly the same filter semantics as ParquetStayStream.
    class FakeStream:
        def __init__(self,dataset_dir,split=None,shuffle=False,seed=0,row_filter=None,**kwargs):
            self.row_filter=row_filter;self.split=split;self.shuffle=shuffle;self.seed=seed
        def __iter__(self):
            rows=allrows.copy()
            if self.shuffle:np.random.default_rng(self.seed).shuffle(rows)
            for s in rows:
                row={'sample_id':s['sample_id'],'split':s['split']}
                if self.split is not None and row['split']!=self.split:continue
                if self.row_filter is not None and not self.row_filter(row):continue
                yield s
    with tempfile.TemporaryDirectory(prefix='ccmedfm_forecast_test_') as td:
        root=Path(td);ds=root/'dataset';ds.mkdir()
        np.save(ds/'type_embeddings.npy',np.random.default_rng(42).normal(size=(227,768)).astype(np.float32))
        with (ds/'event_types.csv').open('w') as f:
            f.write('EVENT_ID,TYPE,NAME,UNIT\n')
            for i in range(1,227):f.write(f'{i},{"OBS" if i<=5 else "PROC"},TEST{i},\n')
        output=root/'run'
        command=['train.py','--dataset-dir',str(ds),'--output-dir',str(output),
                 '--device','cpu','--epochs','2','--run-epochs','1',
                 '--batch-size','4','--max-steps-per-epoch','2',
                 '--val-fraction','.3','--val-max-samples','4',
                 '--lr-warmup-epochs','1','--min-lr-ratio','.5',
                 '--d-model','48','--num-heads','4','--patient-dim','192',
                 '--rope-position-dims','4','--rope-time-dims','8',
                 '--var-within-layers','1','--var-across-layers','1',
                 '--patch-within-layers','1','--patch-across-layers','1',
                 '--max-group-events','6','--groups-per-batch','8',
                 '--gmm-hidden','64','--log-every','1']
        for run in (1,2):
            with patch.object(sys,'argv',command),patch.object(forecasting,'ParquetStayStream',FakeStream):
                train.main()
            ck=torch.load(output/'checkpoint_last.pt',map_location='cpu',weights_only=False)
            check(ck['epoch']==run,'Wrong checkpoint epoch')
            check(ck['method']=='continuous_time_gmm','Wrong method')
            check('head' in ck and 'optimizer' in ck,'Incomplete state')
            if run==1:before=ck['encoder']['var_within.queries'].clone()
            else:check(not torch.equal(before,ck['encoder']['var_within.queries']),
                       'Encoder weights did not advance after resume')
        trainlog=(output/'train_metrics.jsonl').read_text().splitlines()
        vallog=(output/'val_metrics.jsonl').read_text().splitlines()
        check(len(trainlog)==2 and len(vallog)==2,'Missing train/val logs')
        check((output/'val_db_metrics.csv').exists(),'Missing per-DB report')
        metrics=json.loads(vallog[-1]);check(metrics['val_queries']>0,'No val queries')
        print('    PASS resumed epoch 2; val NLL:',metrics['val_balanced_nll'],flush=True)


def main():
    torch.set_num_threads(2)
    test_sampling()
    test_distribution()
    test_encoder_unchanged()
    test_train_resume_in_memory()
    print('ALL FORECASTING TESTS PASSED',flush=True)

if __name__=='__main__':main()
