"""Metrics, per-database breakdown, test predictions and correctness files."""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, cohen_kappa_score, confusion_matrix


def float_or_none(x):
    if x is None: return None
    x=float(x)
    return x if np.isfinite(x) else None


def auc(y, score):
    valid=np.isfinite(y) & np.isfinite(score) & np.isin(y,[0,1])
    if int(valid.sum())<2 or len(np.unique(y[valid]))<2:return None
    return float_or_none(roc_auc_score(y[valid],score[valid]))


def calc(kind,y,p,names):
    if kind=='binary':
        y=y.reshape(-1)
        pp=p.reshape(-1)
        pred=(pp>=0.5).astype(int)
        return {'auroc':auc(y,pp),'accuracy':float(np.mean(pred==y))},[]
    if kind=='multiclass':
        pred=p.argmax(axis=1)
        out={'accuracy':float(np.mean(pred==y))}
        if p.shape[1]==6:
            out['weighted_kappa']=float_or_none(cohen_kappa_score(y,pred,labels=np.arange(6),weights='linear'))
            out['confusion_matrix']=confusion_matrix(y,pred,labels=np.arange(6)).tolist()
        else:
            per=[{'label':names[k],'class_id':k,'n_positive':int((y==k).sum()),
                  'n_negative':int((y!=k).sum()),'auroc':auc((y==k).astype(int),p[:,k])}
                 for k in range(p.shape[1])]
            out['per_class_auroc']=per
            scores=[a['auroc'] for a in per if a['auroc'] is not None]
            out['macro_ovr_auroc']=float(np.mean(scores)) if scores else None
            out['n_auroc_classes']=len(scores)
        return out,[]
    per=[]
    for k,name in enumerate(names):
        good=np.isin(y[:,k],[0,1]); yt=y[good,k]
        per.append({'label':name,'n_valid':int(good.sum()),
                    'n_positive':int(np.sum(yt==1)),'n_negative':int(np.sum(yt==0)),
                    'auroc':auc(yt,p[good,k])})
    scores=[a['auroc'] for a in per if a['auroc'] is not None]
    out={'macro_auroc':float(np.mean(scores)) if scores else None,
         'n_eligible_labels':len(scores),'n_total_labels':len(names)}
    return out,per


def task_score(task:str, scores:dict):
    return {'mortality':scores.get('auroc'),'los':scores.get('weighted_kappa'),
            'readmission':scores.get('macro_ovr_auroc'),
            'phenotyping':scores.get('macro_auroc'),
            'procedure':scores.get('macro_auroc'),
            'medication':scores.get('macro_auroc')}[task]


def metric_name(task:str):
    return {'mortality':'AUROC','los':'Linear weighted Cohen kappa',
            'readmission':'Macro one-vs-rest AUROC','phenotyping':'Macro AUROC',
            'procedure':'Macro AUROC','medication':'Macro AUROC'}[task]


def save_predictions(task,kind,names,sid,db,y,p,out_dir:Path,save_long:bool=False,failed=None,reasons=None):
    pred=pd.DataFrame({'SAMPLE_ID':sid,'SOURCE_DB':db})
    correct=pred.copy()
    failed=np.zeros(len(sid),dtype=bool) if failed is None else np.asarray(failed,dtype=bool)
    reasons=['']*len(sid) if reasons is None else list(reasons)
    if failed.shape!=(len(sid),):raise ValueError('TEST failure mask shape mismatch')
    pred['PREDICTION_FAILED']=failed
    pred['FAILURE_REASON']=reasons
    correct['PREDICTION_FAILED']=failed
    correct['FAILURE_REASON']=reasons
    if kind=='binary':
        predicted=(p.reshape(-1)>=.5).astype(np.int8)
        pred['Y_TRUE']=y.astype(np.int16)
        pred['P_POSITIVE']=p.reshape(-1).astype(np.float32)
        pred['Y_PRED']=predicted
        correct['Y_TRUE']=pred['Y_TRUE']
        correct['Y_PRED']=predicted
        correct['CORRECT']=(predicted==y).astype(np.int8)
    elif kind=='multiclass':
        yp=p.argmax(axis=1).astype(np.int16)
        pred['Y_TRUE']=y.astype(np.int16)
        pred['Y_PRED']=yp
        for k in range(p.shape[1]):pred[f'P_CLASS_{k}']=p[:,k].astype(np.float32)
        correct['Y_TRUE']=pred['Y_TRUE']
        correct['Y_PRED']=yp
        correct['CORRECT']=(yp==y).astype(np.int8)
    else:
        known=np.isin(y,[0,1]); yp=(p>=.5).astype(np.int8)
        nvalid=known.sum(axis=1)
        ncorrect=((yp==y)&known).sum(axis=1)
        correct['N_VALID_LABELS']=nvalid.astype('int16')
        correct['N_CORRECT_LABELS']=ncorrect.astype('int16')
        correct['CORRECT_FRACTION']=np.divide(ncorrect,nvalid,out=np.zeros(len(y),np.float32),where=nvalid>0)
        correct['CORRECT_ALL']=((ncorrect==nvalid)&(nvalid>0)).astype('int8')
        # Build the wide columns once to avoid pandas fragmentation warnings.
        wide={}
        for k,name in enumerate(names):
            wide[f'Y_TRUE::{name}']=y[:,k].astype('int8')
            wide[f'P_POSITIVE::{name}']=p[:,k].astype('float32')
            wide[f'Y_PRED::{name}']=yp[:,k].astype('int8')
        pred=pd.concat([pred,pd.DataFrame(wide)],axis=1)
        if save_long:
            import pyarrow as pa
            import pyarrow.parquet as pq
            final=out_dir/'test_predictions_by_label.parquet'
            temp=out_dir/'test_predictions_by_label.tmp.parquet'
            writer=None
            try:
                for k,name in enumerate(names):
                    block=pd.DataFrame({'SAMPLE_ID':sid,'SOURCE_DB':db,'LABEL_NAME':name,
                                        'Y_TRUE':y[:,k].astype('int8'),
                                        'P_POSITIVE':p[:,k].astype('float32'),
                                        'Y_PRED':yp[:,k].astype('int8'),
                                        'VALID':known[:,k]})
                    tab=pa.Table.from_pandas(block,preserve_index=False)
                    if writer is None:writer=pq.ParquetWriter(str(temp),tab.schema,compression='zstd')
                    writer.write_table(tab)
            finally:
                if writer is not None:writer.close()
            if temp.exists():temp.replace(final)
    pred.to_parquet(out_dir/'test_predictions.parquet',compression='zstd',index=False)
    correct.to_parquet(out_dir/'test_correctness.parquet',compression='zstd',index=False)


def breakdown(task,kind,names,y,p,db,out_dir):
    """Calculate primary metrics over the entire pooled TEST set."""
    overall, per = calc(kind, y, p, names)
    if per:
        pd.DataFrame(per).to_csv(
            out_dir/'per_label.csv',
            index=False,
            encoding='utf-8-sig',
        )
    return overall, per, []
