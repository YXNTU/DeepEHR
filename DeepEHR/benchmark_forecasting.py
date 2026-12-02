#!/usr/bin/env python3
"""Profile CPU parquet reading + dynamic history/query sampling without GPU allocation.

python benchmark_forecasting.py --max-shards 2 --max-samples 2048
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from torch.utils.data import DataLoader
from forecasting import ForecastOptions,ForecastStayStream,collate_forecast,obs_type_ids

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'dataset')
    p.add_argument('--max-shards',type=int,default=2)
    p.add_argument('--max-samples',type=int,default=2048)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--val-fraction',type=float,default=.02)
    p.add_argument('--pretrain-split',choices=['all','train'],default='train')
    p.add_argument('--report',type=Path,default=None)
    a=p.parse_args()
    opts=ForecastOptions()
    ds=ForecastStayStream(a.dataset_dir,obs_type_ids(a.dataset_dir),opts,
          seed=a.seed,epoch=0,validation=False,val_fraction=a.val_fraction,
          source_split=a.pretrain_split,max_shards=a.max_shards,
          max_samples=a.max_samples)
    loader=DataLoader(ds,batch_size=a.batch_size,num_workers=0,collate_fn=collate_forecast)
    patients=0;queries=0;history_events=0
    dbs=Counter();lag_counts=[0,0,0];q_types=Counter()
    tic=time.perf_counter()
    for batch in loader:
        n=len(batch['history']);patients+=n
        queries+=len(batch['value']);history_events+=batch['events_in_history']
        dbs.update(batch['db']);q_types.update(batch['type_id'].tolist())
        lag=(batch['time']-batch['cutoff'][batch['patient']]).numpy()
        count=np.bincount(np.searchsorted([opts.near_h,opts.mid_h],lag),minlength=3)
        lag_counts=[x+int(y) for x,y in zip(lag_counts,count)]
    sec=time.perf_counter()-tic
    report={'eligible_patients':patients,'source_stays_examined':ds.total_examined,
      'source_stays_skipped':ds.total_skipped,'queries':queries,
      'history_events':history_events,'mean_history_events':history_events/max(patients,1),
      'mean_queries_per_patient':queries/max(patients,1),
      'seconds':sec,'patients_per_second_cpu_pipeline':patients/max(sec,1e-9),
      'queries_per_second_cpu_pipeline':queries/max(sec,1e-9),
      'db_patient_counts':dict(dbs),'lag_bin_counts':lag_counts,
      'observed_target_types':len(q_types),
      'most_frequent_target_types':q_types.most_common(12)}
    print(json.dumps(report,indent=2,ensure_ascii=False))
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__':main()
