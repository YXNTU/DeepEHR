"""Check all downstream DeepEHR metrics and TEST prediction files."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from common import TASK_FILES, say

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--result-dir',default='result')
    p.add_argument('--model-name',default='DeepEHR')
    p.add_argument('--tasks',nargs='+',default=list(TASK_FILES))
    a=p.parse_args()
    root=Path(a.result_dir)/a.model_name
    for task in a.tasks:
        out=root/task
        need=['metrics.json','test_predictions.parquet','test_correctness.parquet','test_failures.csv','best_model.pt']
        missing=[name for name in need if not (out/name).is_file()]
        if missing:raise FileNotFoundError(f'{task}: missing {missing}')
        m=json.loads((out/'metrics.json').read_text(encoding='utf8'))
        pds=pd.read_parquet(out/'test_predictions.parquet')
        corr=pd.read_parquet(out/'test_correctness.parquet')
        if len(pds)!=m['n_test'] or len(corr)!=len(pds):raise ValueError(f'{task}: row mismatch')
        if pds.SAMPLE_ID.duplicated().any() or not np.array_equal(pds.SAMPLE_ID,corr.SAMPLE_ID):
            raise ValueError(f'{task}: sample_id mismatch/duplicates')
        if int(pds.PREDICTION_FAILED.sum())!=m['n_test_failed']:
            raise ValueError(f'{task}: failed count mismatch')
        if task in ('mortality','los','readmission'):
            if int(corr.loc[corr.PREDICTION_FAILED,'CORRECT'].sum())!=0:
                raise ValueError(f'{task}: failed TEST rows incorrectly counted correct')
        say(f'[OK] {task}: {m["primary_metric"]}={m["primary_score"]}; n_test={len(pds)}')
    say('[CHECK OK] All requested outputs present and aligned.')

if __name__=='__main__':main()
