#!/usr/bin/env python3
"""Standalone reproducible forecasting validation using a trained checkpoint.

python evaluate.py --output-dir runs/foundation_forecasting --val-max-samples 0
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from model import DeepEHR,ModelConfig
from data import load_biolord
from forecasting import DistributionHead, ForecastOptions
from train import METHOD,evaluate_model,device_of,log,jsonl

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description='Standalone held-out forecast evaluation')
    p.add_argument('--output-dir',type=Path,default=ROOT/'runs'/'foundation_forecasting')
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'dataset')
    p.add_argument('--checkpoint',type=Path,default=None)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--groups-per-batch',type=int,default=384)
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--read-batch-size',type=int,default=64)
    p.add_argument('--val-max-samples',type=int,default=0,help='0: all held-out SSL validation patients')
    p.add_argument('--max-shards',type=int,default=0)
    p.add_argument('--amp',action='store_true')
    a=p.parse_args()
    ck=a.checkpoint or a.output_dir/'checkpoint_last.pt'
    state=torch.load(ck,map_location='cpu',weights_only=False)
    if state.get('method')!=METHOD:raise ValueError('Wrong checkpoint method')
    m=state['method_config']
    lr=state['lr_config']
    a.seed=m['seed'];a.val_fraction=m['val_fraction'];a.pretrain_split=m['source_split']
    a.max_samples=0
    a.near_h=m['forecast']['near_h'];a.mid_h=m['forecast']['mid_h']
    a.no_clip_aware=not m['clip_aware']
    cfg=ModelConfig(**state['model_config']);cfg.groups_per_batch=a.groups_per_batch
    cfg.validate();device=device_of(a)
    model=DeepEHR(cfg,load_biolord(a.dataset_dir)).to(device)
    model.load_state_dict(state['encoder'],strict=True)
    head=DistributionHead(cfg.patient_dim,n_components=m['head']['components'],
                          hidden=m['head']['hidden'],min_std=m['head']['min_std']).to(device)
    head.load_state_dict(state['head'],strict=True)
    if a.val_fraction<=0:
        raise ValueError('Checkpoint has val_fraction=0; there is no independent SSL holdout')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    v=evaluate_model(a,model,head,np.asarray(m['obs_ids']),ForecastOptions(**m['forecast']),
                     device,int(state['epoch']),detail=True)
    jsonl(a.output_dir/'eval_metrics.jsonl',v)
    print(json.dumps(v,ensure_ascii=False,indent=2),flush=True)
    print('[DETAIL] val_type_metrics.csv, val_db_metrics.csv, val_horizon_metrics.csv',flush=True)

if __name__=='__main__':main()
