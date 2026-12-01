"""Explicit TEST failure accounting for every eligible test SAMPLE_ID.

For AUROC no per-patient binary 'correctness' is mathematically defined. To honor
an intentionally conservative scoring protocol, failed samples receive the
worst-case probability *in a separate scoring-only postprocess*, after inference.
This references gold labels ONLY for failure penalties, NEVER as model features.
Scores are labelled as failure-penalized in metrics.json and MUST NOT be presented
as ordinary model probabilities for the flagged samples.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def penalize_test_failures(kind, truth, probabilities, input_invalid=None, extra_invalid=None):
    y=np.asarray(truth)
    p=np.asarray(probabilities,dtype=np.float32).copy()
    n=len(y)
    if len(p)!=n:raise ValueError(f'Prediction length mismatch: {len(p)} vs {n} TEST stays')
    bad=np.zeros(n,dtype=bool)
    reason=np.full(n,'',dtype=object)

    def mark(mask,text):
        nonlocal bad,reason
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=(n,):raise ValueError('Failure mask shape mismatch')
        if not mask.any():return
        for i in np.flatnonzero(mask):
            reason[i]=str(reason[i])+';'+text if reason[i] else text
        bad |= mask

    if input_invalid is not None:mark(input_invalid,'missing_or_invalid_input')
    if extra_invalid is not None:mark(extra_invalid,'prediction_exception')
    if kind=='binary':
        if p.shape not in ((n,),(n,1)):
            raise ValueError(f'Wrong binary probability shape {p.shape}, expected {(n,)} or {(n,1)}')
        p=p.reshape(-1)
        mark(~np.isfinite(p)|(p<0)|(p>1),'invalid_probability')
        p[bad]=np.where(y[bad].reshape(-1)==1,0.,1.)
    elif kind=='multiclass':
        if p.ndim!=2 or p.shape[0]!=n or p.shape[1]<2:
            raise ValueError(f'Wrong multiclass probability shape {p.shape}')
        invalid=~np.isfinite(p).all(axis=1)|np.any((p<0)|(p>1),axis=1)
        invalid |= ~np.isclose(np.where(np.isfinite(p),p,0).sum(axis=1),1.,rtol=1e-3,atol=1e-3)
        mark(invalid,'invalid_probability')
        if bad.any():
            idx=np.flatnonzero(bad)
            truth_class=y[idx].astype(np.int64).reshape(-1)
            if p.shape[1]==5:
                # Readmission uses macro OvR AUROC: a failed sample should
                # receive the worst-case score for EACH one-vs-rest class.
                # These rows are deliberately NON-normalized scoring-only
                # scores, not legitimate softmax probabilities.
                p[bad]=1.
                p[idx,truth_class]=0.
            else:
                # LOS has weighted kappa, based on hard predicted class.
                p[bad]=0.
                wrong=(truth_class+1)%p.shape[1]
                p[idx,wrong]=1.
    elif kind=='multilabel':
        if p.shape!=y.shape:
            raise ValueError(f'Wrong multi-label probability shape {p.shape}, expected {y.shape}')
        mark(~np.isfinite(p).all(axis=1)|np.any((p<0)|(p>1),axis=1),'invalid_probability')
        if bad.any():
            valid=np.isin(y[bad],[0,1])
            p[bad]=np.where(valid,1.-np.clip(y[bad],0.,1.),0.5)
    else:raise ValueError(kind)
    if not np.isfinite(p).all():raise AssertionError('Nonfinite probability after penalty')
    return p,bad,reason


def save_failure_rows(out, sid, db, bad, reason):
    out.mkdir(parents=True,exist_ok=True)
    failed=pd.DataFrame({'SAMPLE_ID':np.asarray(sid)[bad],
                         'SOURCE_DB':np.asarray(db)[bad],
                         'REASON':np.asarray(reason,dtype=str)[bad]})
    failed.to_csv(out/'test_failures.csv',index=False,encoding='utf-8-sig')
    return int(bad.sum())
