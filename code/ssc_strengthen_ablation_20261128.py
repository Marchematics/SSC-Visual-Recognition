"""Remote-only training-holdout selection and independent primary confirmation."""
import argparse,json,time,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train_full_ssc import Hash,make_heads,ProtoHead,learn,codes
from ssc_struct_train import preprocess_pair,probes_tv


def fit(x,y,k,recipe,seed):
    import math
    torch.manual_seed(seed)
    model=Hash(x.shape[1],k,hidden=2048).to(x.device)
    heads=nn.ModuleList(list(make_heads(k).values())).to(x.device)
    proto=ProtoHead(k,100,.1).to(x.device)
    opt=torch.optim.AdamW([*model.parameters(),*heads.parameters()],lr=.003,weight_decay=.0001)
    gen=torch.Generator().manual_seed(seed+12345)
    for epoch in range(120):
        progress=epoch/119
        for group in opt.param_groups:group['lr']=.0002+.5*.0028*(1+math.cos(math.pi*progress))
        tau=1.-.8*progress
        for ids in torch.randperm(len(y),generator=gen).split(4096):
            ids=ids.to(x.device);hard,z=model(x[ids]);labels=y[ids]
            soft=torch.tanh(z/tau)
            q=hard if recipe=='identity_mean' else hard.detach()+soft-soft.detach()
            if recipe in ('bounded_drop_mean','full'):q=F.dropout(q,p=.1,training=True)
            losses=torch.stack([F.cross_entropy(h(q),labels,label_smoothing=0.) for h in heads])
            loss=.2*torch.logsumexp(losses/.2,dim=0) if recipe=='full' else losses.mean()
            loss+=F.cross_entropy(proto(q,labels),labels)
            loss+=.01*z.mean(0).square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if epoch%30==29:print('TRAIN',recipe,k,seed,epoch+1,float(loss.detach()),flush=True)
    return model.eval()

def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.15)
    device=torch.device('cuda:0');a.output.mkdir(parents=True,exist_ok=False)
    raw=np.load(a.data/'F_train.npy').astype('f4');y=np.load(a.data/'y_train.npy').astype('int64')
    v=np.load(a.data/'F_val.npy').astype('f4');vy=np.load(a.data/'y_val.npy').astype('int64')
    x,v=preprocess_pair(raw,v);tx=torch.as_tensor(x,device=device);tv=torch.as_tensor(v,device=device);ty=torch.as_tensor(y,device=device)
    recipes=['identity_mean','bounded_mean','bounded_drop_mean','full']
    result={'complete':False,'bits':128,'width':2048,'epochs':120,'recipes':recipes,'rows':[]}
    for recipe in recipes:
        for seed in (0,1,2):
            model=fit(tx,ty,128,recipe,seed)
            train,test=codes(model,tx),codes(model,tv)
            scores=probes_tv(train,y,test,vy,steps=1000,seed=seed)
            wire={k:np.packbits(z>0,axis=1) for k,z in [('train_wire',train),('eval_wire',test)]}
            np.savez_compressed(a.output/f'{recipe}-{seed}.npz',**wire)
            torch.save(model.state_dict(),a.output/f'{recipe}-{seed}.pt')
            result['rows'].append({'recipe':recipe,'seed':seed,'scores':scores})
            assert all(np.isfinite(v) for v in scores.values())
            (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
            print('ABLATION',recipe,seed,scores,flush=True)
            del model;torch.cuda.empty_cache()
    result['complete']=len(result['rows'])==12 and len({(r['recipe'],r['seed']) for r in result['rows']})==12
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
