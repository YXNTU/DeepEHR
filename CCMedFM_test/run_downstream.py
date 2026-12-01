"""Frozen CCMedFM patient embeddings -> downstream 6-task supervised heads.

All labels, TASK metrics, and custom TEST failure scoring are identical to
four_baselines_aligned. No original event preprocessing or encoder inference.
"""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import (TASK_FILES, TASK_NCLASS, TaskData, json_save, registry_read,
                    resolve_dataset, say, seed_all)
from embeddings import EmbeddingBank
from evaluation import penalize_test_failures, save_failure_rows
from metrics import breakdown, metric_name, save_predictions, task_score

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


class FrozenEmbeddingHead(nn.Module):
    def __init__(self, d_in: int, d_out: int, head: str, hidden: int, dropout: float):
        super().__init__()
        if head == 'linear':
            self.layers = nn.Linear(d_in,d_out)
        elif head == 'mlp':
            self.layers = nn.Sequential(nn.LayerNorm(d_in),nn.Linear(d_in,hidden),
                                        nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden,d_out))
        else:
            raise ValueError(head)
    def forward(self,x):
        return self.layers(x)


def loss_parts(logits:torch.Tensor,y:torch.Tensor,kind:str):
    if kind=='multiclass':
        return F.cross_entropy(logits.float(),y.long(),reduction='sum'),int(len(y))
    target = y.reshape(-1,1) if kind=='binary' else y
    valid = (target==0)|(target==1)
    count = int(valid.sum().item())
    if count==0:
        return None,0
    raw = F.binary_cross_entropy_with_logits(logits.float(),torch.clamp(target,0,1),reduction='none')
    return (raw*valid).sum(),count


def iter_batches(index,batch):
    for start in range(0,len(index),batch):
        yield index[start:start+batch]


def make_batch(bank:EmbeddingBank,task_data:TaskData,task_rows,device,kind):
    x,missing=bank.fetch(task_data.pos[task_rows])
    np.nan_to_num(x,copy=False,nan=0.,posinf=0.,neginf=0.)
    y = task_data.y[task_rows]
    xt = torch.from_numpy(x).to(device)
    yt = torch.as_tensor(y,device=device,dtype=torch.long if kind=='multiclass' else torch.float32)
    return xt,yt,missing


def train_one(task, d, bank, model_out, args, device):
    if (model_out/'metrics.json').exists() and not args.force:
        meta=json.loads((model_out/'metrics.json').read_text(encoding='utf-8'))
        if (meta.get('source_embedding_dir')!=str(bank.root)
                or meta.get('embedding_manifest_sha256')!=bank.manifest_sha256
                or meta.get('head_type')!=args.head):
            raise ValueError(f'Existing output {model_out} belongs to different embedding/head; use a new --model-name')
        needed=['test_predictions.parquet','test_correctness.parquet','test_failures.csv','best_model.pt']
        if any(not (model_out/name).exists() for name in needed):
            raise RuntimeError(f'Incomplete result in {model_out}; inspect or use --force')
        say(f'[SKIP] {model_out} completed')
        return
    if args.force and model_out.is_dir():
        shutil.rmtree(model_out)
    model_out.mkdir(parents=True,exist_ok=True)
    train_rows, val_rows, test_rows = d.split(seed=args.seed,val_fraction=args.val_fraction)
    tr_covered=bank.present[d.pos[train_rows]]
    va_covered=bank.present[d.pos[val_rows]]
    train_rows=train_rows[tr_covered]
    val_rows=val_rows[va_covered]
    if len(train_rows)<2 or len(val_rows)<2:
        raise ValueError(f'{task}: no usable training/validation embeddings')
    if args.max_train_samples and len(train_rows)>args.max_train_samples:
        train_rows=np.random.default_rng(args.seed).choice(train_rows,args.max_train_samples,replace=False)
        say(f'[PILOT] {task}: limiting training to {len(train_rows):,} patients')
    nout = TASK_NCLASS[task] if d.kind=='multiclass' else (len(d.names) if d.kind=='multilabel' else 1)
    config={'task':task,'head_type':args.head,'model_name':args.model_name,'hidden':args.hidden,
            'dropout':args.dropout,'batch_size':args.batch_size,'epochs':args.epochs,
            'patience':args.patience,'lr':args.lr,'weight_decay':args.weight_decay,
            'seed':args.seed,'val_fraction':args.val_fraction,
            'embedding_dir':str(bank.root),'embedding_dim':bank.dim,
            'checkpoint_epoch':bank.manifest.get('checkpoint_epoch'),
            'embedding_manifest_sha256':bank.manifest_sha256,
            'max_train_samples':args.max_train_samples,'n_train':len(train_rows),
            'n_val':len(val_rows),'n_test':len(test_rows),'target_names':d.names}
    seed_all(args.seed)
    net=FrozenEmbeddingHead(bank.dim,nout,args.head,args.hidden,args.dropout).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    statefile=model_out/'training_state.pt'; bestfile=model_out/'best_model.pt'
    best=float('inf');best_epoch=0;bad_epochs=0;start_epoch=1;history=[]
    if statefile.exists():
        state=torch.load(statefile,map_location='cpu',weights_only=False)
        if state['config'] != config:
            raise RuntimeError(f'Checkpoint settings changed at {model_out}; use new --model-name or --force')
        net.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        for state_dict in optimizer.state.values():
            for k,value in state_dict.items():
                if isinstance(value,torch.Tensor):state_dict[k]=value.to(device)
        start_epoch=int(state['epoch'])+1
        best=float(state['best']);best_epoch=int(state['best_epoch'])
        bad_epochs=int(state['bad_epochs']);history=list(state['history'])
        say(f'[RESUME] {task} at epoch {start_epoch}; best={best_epoch}')
    say(f'[TRAIN] {task} train={len(train_rows):,} val={len(val_rows):,} test={len(test_rows):,} '
        f'out={nout} head={args.head} device={device}')
    for ep in range(start_epoch,args.epochs+1):
        net.train();rng=np.random.default_rng(args.seed+ep)
        permutation=rng.permutation(train_rows)
        train_loss=0.;train_denom=0;ts=time.monotonic()
        for ids in iter_batches(permutation,args.batch_size):
            x,y,invalid=make_batch(bank,d,ids,device,d.kind)
            if invalid.any():
                # Do not substitute a missing/invalid embedding with fake patient features.
                valid=torch.as_tensor(~invalid,device=device)
                x=x[valid];y=y[valid]
            if not len(x):continue
            optimizer.zero_grad(set_to_none=True)
            logits=net(x)
            loss,n=loss_parts(logits,y,d.kind)
            if n==0:continue
            objective=loss/n
            if not torch.isfinite(objective):raise FloatingPointError(f'{task} epoch{ep}: nonfinite train loss')
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.)
            optimizer.step()
            train_loss+=float(loss.detach());train_denom+=n
        net.eval();val_loss=0.;val_denom=0
        with torch.inference_mode():
            for ids in iter_batches(val_rows,args.batch_size):
                x,y,invalid=make_batch(bank,d,ids,device,d.kind)
                if invalid.any():
                    good=torch.as_tensor(~invalid,device=device)
                    x=x[good];y=y[good]
                if not len(x):continue
                loss,n=loss_parts(net(x),y,d.kind)
                if n:
                    val_loss+=float(loss);val_denom+=n
        if val_denom==0:raise ValueError(f'{task}: validation has no known labels')
        avg_train=train_loss/max(train_denom,1);avg_val=val_loss/val_denom
        if not np.isfinite(avg_train) or not np.isfinite(avg_val):
            raise FloatingPointError(f'{task} epoch{ep}: nonfinite loss')
        improved=avg_val < best-1e-6
        if improved:
            best=avg_val;best_epoch=ep;bad_epochs=0
            torch.save({'model':net.state_dict(),'config':config,'epoch':ep,'best_val_loss':best},bestfile)
        else:
            bad_epochs+=1
        history.append({'epoch':ep,'train_loss':avg_train,'val_loss':avg_val,
                        'seconds':round(time.monotonic()-ts,3),'best_epoch':best_epoch})
        torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict(),
                    'epoch':ep,'history':history,'best':best,'best_epoch':best_epoch,
                    'bad_epochs':bad_epochs,'config':config},statefile)
        json_save(model_out/'history.json',history)
        say(f'[{task}] epoch={ep}/{args.epochs} train_loss={avg_train:.6f} '
            f'val_loss={avg_val:.6f} best_epoch={best_epoch} time={history[-1]["seconds"]}s')
        if bad_epochs>=args.patience:
            say(f'[EARLY STOP] {task} no improvement for {args.patience} epochs')
            break
    if not bestfile.exists():
        raise FileNotFoundError(f'{task}: best model missing: {bestfile}')
    best_state=torch.load(bestfile,map_location='cpu',weights_only=False)
    if best_state['config']!=config:raise RuntimeError(f'{task}: best model configuration mismatch')
    net.load_state_dict(best_state['model']);net.eval()
    raw=np.full((len(test_rows),nout),np.nan,dtype=np.float32)
    failures=np.zeros(len(test_rows),dtype=bool)
    with torch.inference_mode():
        for start in range(0,len(test_rows),args.batch_size):
            ids=test_rows[start:start+args.batch_size]
            x,y,bad=make_batch(bank,d,ids,device,d.kind)
            failures[start:start+len(ids)]=bad
            try:
                pred=net(x)
                if d.kind=='multiclass':p=torch.softmax(pred.float(),dim=1)
                else:p=torch.sigmoid(pred.float())
                raw[start:start+len(ids)]=p.cpu().numpy()
            except (RuntimeError,FloatingPointError,ValueError) as e:
                failures[start:start+len(ids)]=True
                say(f'[WARN] {task} TEST inference failed for batch {start}: {e}')
    if d.kind=='binary':raw=raw[:,0]
    scored,failed,reasons=penalize_test_failures(
        d.kind,d.y[test_rows],raw,input_invalid=failures)
    num_failed=save_failure_rows(model_out,d.sid[test_rows],d.db[test_rows],failed,reasons)
    scores,_,_=breakdown(task,d.kind,d.names,d.y[test_rows],scored,d.db[test_rows],model_out)
    save_predictions(task,d.kind,d.names,d.sid[test_rows],d.db[test_rows],d.y[test_rows],scored,
                     model_out,save_long=args.save_long,failed=failed,reasons=reasons)
    report={'model':args.model_name,'task':task,'kind':d.kind,'head_type':args.head,
            'primary_metric':metric_name(task),'primary_score':task_score(task,scores),
            'test_metrics':scores,'n_train':len(train_rows),'n_val':len(val_rows),
            'n_test':len(test_rows),'best_epoch':best_epoch,'best_val_loss':best,
            'label_names':d.names,'label_file':str(d.file),'seed':args.seed,
            'validation_fraction_within_train':args.val_fraction,
            'source_embedding_dir':str(bank.root),
            'source_embedding_manifest':bank.manifest,
            'embedding_manifest_sha256':bank.manifest_sha256,
            'embedding_dim':bank.dim,
            'feature_source':'Frozen pretrained CCMedFM 0-48h 768D embeddings; no static',
            'n_test_failed':num_failed,'n_test_label_unavailable':d.invalid_test,
            'n_train_missing_embedding':int((~tr_covered).sum()),
            'n_val_missing_embedding':int((~va_covered).sum()),
            'test_failure_policy':'Retain all eligible TEST with labels; penalize missing/nonfinite outputs using label-opposed scoring-only values (same as four_baselines_aligned).',
            'unknown_labels_masked':True,'test_used_for_supervised_training':False,
            'ssl_pretraining_transductive':True,'hyperparameters':config,
            'test_predictions_file':'test_predictions.parquet',
            'test_correctness_file':'test_correctness.parquet'}
    json_save(model_out/'metrics.json',report)
    say(f'[DONE] {task}: {report["primary_metric"]}={report["primary_score"]} '
        f'best_epoch={best_epoch} TEST={len(test_rows):,} failed={num_failed}')
    del net,optimizer
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser(description='CCMedFM downstream: frozen embeddings -> six clinical tasks')
    p.add_argument('--dataset-dir',default=str(PROJECT/'HarmoICU'/'dataset'))
    p.add_argument('--embedding-dir',default=str(PROJECT/'CCMedFM'/'runs'/'foundation_forecasting'/'embeddings'))
    p.add_argument('--result-dir',default=str(ROOT/'result'))
    p.add_argument('--model-name',default='ccmedfm')
    p.add_argument('--tasks',nargs='+',default=['all'],choices=['all',*TASK_FILES])
    p.add_argument('--head',choices=['mlp','linear'],default='mlp')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--hidden',type=int,default=256)
    p.add_argument('--dropout',type=float,default=.2)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--val-fraction',type=float,default=.1)
    p.add_argument('--max-train-samples',type=int,default=0,help='PILOT ONLY; 0 = all TRAIN rows')
    p.add_argument('--force',action='store_true',help='Delete and replace selected task output')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--save-long',action='store_true')
    args=p.parse_args()
    if not args.model_name or '/' in args.model_name or '\\' in args.model_name:
        raise ValueError('--model-name must be a simple folder name')
    if args.batch_size<1 or args.epochs<1 or args.patience<1 or args.hidden<1 or not (0<=args.dropout<1):
        raise ValueError('Invalid training hyperparameters')
    if not (0<args.val_fraction<.5):raise ValueError('Invalid --val-fraction')
    ds=resolve_dataset(args.dataset_dir)
    registry=registry_read(ds)
    bank=EmbeddingBank(args.embedding_dir,registry)
    say(f'[EMBEDDINGS] {json.dumps(bank.describe(),ensure_ascii=False)}')
    if bank.n_missing:
        say(f'[WARNING] {bank.n_missing} official stays lack exported embeddings. TEST failures will be penalized.')
    tasks=list(TASK_FILES) if 'all' in args.tasks else list(dict.fromkeys(args.tasks))
    for name in tasks:
        d=TaskData(ds,registry,name)
        if args.check_only:
            tr,va,te=d.split(args.seed,args.val_fraction)
            say(f'[CHECK] {name}: train={len(tr)} val={len(va)} test={len(te)} '
                f'covered={int(bank.present[d.pos].sum())}/{len(d.pos)}')
    if args.check_only:
        say('[CHECK OK] Embedding files / indices / label tasks / split verified; no training performed.')
        return
    seed_all(args.seed)
    torch.set_num_threads(min(8,os.cpu_count() or 8))
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if args.device!='auto':dev=args.device
    if dev=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA selected but unavailable')
    device=torch.device(dev)
    for name in tasks:
        d=TaskData(ds,registry,name)
        train_one(name,d,bank,Path(args.result_dir)/args.model_name/name,args,device)
    say('[COMPLETE] All selected downstream tasks finished.')

if __name__=='__main__':main()
