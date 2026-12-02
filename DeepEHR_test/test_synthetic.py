"""End-to-end synthetic integration test, no real EHR and no PyArrow needed.

The pandas parquet shim is active only inside this script. Official training
always needs real PyArrow/Parquet and never uses this test shim.
"""
from pathlib import Path
import os
import tempfile
import json
import numpy as np
import pandas as pd
import run_downstream


def test():
    # Stand-in for Parquet I/O for systems without PyArrow; TEST PROCESS ONLY.
    old_reader,old_writer=pd.read_parquet,pd.DataFrame.to_parquet
    pd.read_parquet=lambda path,*args,**kwargs:pd.read_pickle(path)
    pd.DataFrame.to_parquet=lambda self,path,*args,**kwargs:self.to_pickle(path)
    try:
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ds=root/'HarmoICU'/'dataset';emb=root/'DeepEHR'/'runs'/'foundation_forecasting'/'embeddings'
            (ds/'LABEL').mkdir(parents=True);emb.mkdir(parents=True)
            ntrain,ntest=180,60;n=ntrain+ntest;dim=768
            rng=np.random.default_rng(42)
            sample_ids=np.arange(10001,10001+n,dtype=np.int64)
            reg=pd.DataFrame({'SAMPLE_ID':sample_ids,
                              'PARTITION':['TRAIN']*ntrain+['TEST']*ntest,
                              'SOURCE_DB':['MIMIC4']*n})
            reg.to_csv(ds/'train_test.csv',index=False)
            arrays=[]
            for s,(a,b) in enumerate(((0,ntrain),(ntrain,n))):
                x=rng.normal(size=(b-a,dim)).astype('float32')
                x[:,0] += rng.integers(-1,2,size=b-a)
                np.save(emb/('train_embeddings.npy' if s==0 else 'test_embeddings.npy'),x)
                ind=pd.DataFrame({'sample_id':sample_ids[a:b],
                    'split':np.full(b-a,s,dtype=np.uint8),'source_db':['MIMIC4']*(b-a),
                    'row_index':np.arange(b-a,dtype=np.int64)})
                ind.to_parquet(emb/('train_index.parquet' if s==0 else 'test_index.parquet'))
                arrays.append(x)
            manifest={'format':'npy','embedding_dim':768,'embedding_dtype':'float32',
                'num_samples':n,'input_augmentation':'none','checkpoint_epoch':100,
                'splits':{'train':{'num_samples':ntrain},'test':{'num_samples':ntest}}}
            (emb/'manifest.json').write_text(json.dumps(manifest))
            x=np.concatenate(arrays)
            mort=(x[:,0]+rng.normal(scale=.6,size=n)>0).astype('int8')
            labels={
                'mortality.csv':pd.DataFrame({'SAMPLE_ID':sample_ids,'LABEL':mort}),
                'los_6class.csv':pd.DataFrame({'SAMPLE_ID':sample_ids,'LABEL':rng.integers(0,6,n)}),
                'icu_readmission_5class.csv':pd.DataFrame({'SAMPLE_ID':sample_ids,'LABEL':rng.integers(0,5,n)}),
                'phenotyping.csv':pd.DataFrame({'SAMPLE_ID':sample_ids,**{
                    f'phenotype_{j}':rng.integers(0,2,n) for j in range(42)}}),
                'procedure_after48.csv':pd.DataFrame({'SAMPLE_ID':sample_ids,**{
                    f'procedure_{j}':rng.integers(0,2,n) for j in range(3)}}),
                'medication_after48.csv':pd.DataFrame({'SAMPLE_ID':sample_ids,**{
                    f'medication_{j}':rng.integers(0,2,n) for j in range(4)}}),
            }
            labels['phenotyping.csv'].loc[2:8,'phenotype_0']=-1
            for file,df in labels.items():df.to_csv(ds/'LABEL'/file,index=False)
            import sys
            saved=list(sys.argv)
            sys.argv=['run_downstream.py','--dataset-dir',str(ds),'--embedding-dir',str(emb),
                '--result-dir',str(root/'result'),'--epochs','2','--patience','2',
                '--batch-size','32','--device','cpu']
            try:run_downstream.main()
            finally:sys.argv=saved
            for task in run_downstream.TASK_FILES:
                out=root/'result'/'DeepEHR'/task
                data=json.loads((out/'metrics.json').read_text())
                assert data['n_test']==ntest,(task,data)
                p=pd.read_parquet(out/'test_predictions.parquet')
                assert np.array_equal(p.SAMPLE_ID.to_numpy(),sample_ids[ntrain:])
                assert (out/'best_model.pt').exists()
                assert (out/'test_correctness.parquet').exists()
                print('TEST OK',task,data['primary_metric'],data['primary_score'])
        print('ALL SYNTHETIC TASKS PASSED')
    finally:
        pd.read_parquet, pd.DataFrame.to_parquet=old_reader,old_writer

if __name__=='__main__':test()
