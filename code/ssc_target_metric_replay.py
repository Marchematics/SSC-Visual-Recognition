"""Re-fit a retrieval receiver on previously unseen classes from archived wire bytes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ssc_receiver_replay import paired, retrieval
from ssc_residual_transfer import digest


def fit(train,y,test,classes,seed,kind):
    torch.manual_seed(seed)
    d=train.device
    mu=train.mean(0); sd=train.std(0,unbiased=False).clamp_min(1e-6)
    x,v=(train-mu)/sd,(test-mu)/sd
    if kind=='linear':
        encoder=nn.Linear(x.shape[1],64).to(d)
    else:
        encoder=nn.Sequential(nn.Linear(x.shape[1],256),nn.GELU(),nn.Linear(256,64)).to(d)
    clf=nn.Parameter(torch.randn(classes,64,device=d)*.01)
    opt=torch.optim.AdamW([*encoder.parameters(),clf],lr=.002,weight_decay=.0001)
    generator=torch.Generator(device=d).manual_seed(seed+499)
    for _ in range(60):
        for i in torch.randperm(len(y),device=d,generator=generator).split(1024):
            q=F.normalize(encoder(x[i]))
            labels=y[i]
            logits=12*q@F.normalize(clf).T
            loss=F.cross_entropy(logits,labels)
            sim=q@q.T/.12
            eye=torch.eye(len(i),dtype=torch.bool,device=d)
            po=(labels[:,None]==labels[None,:])&~eye
            count=po.sum(1)
            lp=sim-sim.masked_fill(eye,-1e9).logsumexp(1,keepdim=True)
            loss-=.5*((lp*po).sum(1)/count.clamp_min(1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    encoder.eval()
    with torch.inference_mode():return encoder(v)


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    d=torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    record=dict(complete=False,seed=a.seed,source='ImageNet-100 80/20',rows={},checkpoints={},
                epochs=60,runner_sha256=digest(Path(__file__)))
    metrics={'linear':{},'mlp':{}}
    report=json.loads((a.replay/'result.json').read_text())
    if not report['complete'] or report['seed']!=a.seed:raise ValueError('Invalid source record')
    source=report['train_class_ids']; classes=report['test_class_ids']
    if set(source)&set(classes) or len(classes)!=20:raise ValueError('Class split overlap')
    y0,y1=[np.load(a.data/f'y_{k}.npy',allow_pickle=False) for k in ('train','val')]
    s=np.isin(y0,source); s0,s1=np.isin(y0,classes),np.isin(y1,classes)
    y=torch.as_tensor(np.searchsorted(classes,y0[s0]),device=d)
    test_y=y1[s1]
    for method in ('clean','itq','supervised','split'):
        f=a.replay/f'{method}.npz'
        expect=report['rows'][method]['sha256']
        if digest(f)!=expect:raise ValueError('Archived prediction file hash mismatch')
        record['checkpoints'][method]=expect
        with np.load(f,allow_pickle=False) as m:
            if not np.array_equal(m['labels'],test_y):raise ValueError('Evaluation row mismatch')
            if method=='clean':
                tr,te=[torch.as_tensor(np.load(a.data/f'F_{z}.npy',allow_pickle=False),device=d) for z in ('train','val')]
                mu=tr[s].mean(0);std=tr[s].std(0,unbiased=False).clamp_min(1e-6)
                x,v=(tr[s0]-mu)/std,(te[s1]-mu)/std
            else:
                x,v=[torch.as_tensor(np.unpackbits(m[z],axis=1),device=d).float()*2-1 for z in ('train_wire','eval_wire')]
        row={'cosine_map':report['rows'][method]['map']}
        p={}
        for kind in ('linear','mlp'):
            emb=fit(x,y,v,len(classes),a.seed,kind)
            ap,rc=retrieval(emb,test_y)
            metrics[kind][method]=ap
            row[kind+'_map']=float(ap.mean());row[kind+'_recall']=rc.mean(0).tolist();p[kind]=ap
            if method=='split':
                row[kind+'_itq']=paired(ap,metrics[kind]['itq'])
                row[kind+'_clean']=paired(ap,metrics[kind]['clean'])
        f=a.output/f'{method}.npz';np.savez_compressed(f,y=test_y,**p);row['sha256']=digest(f)
        record['rows'][method]=row
        (a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
        print(method,row,flush=True)
    record['complete']=True
    (a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('replay','data','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seed',required=True,type=int)
    run(p.parse_args())
