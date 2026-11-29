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
            q=hard.detach()+soft-soft.detach()
            if recipe in ('drop','smoothdrop'):q=F.dropout(q,p=.1,training=True)
            losses=torch.stack([F.cross_entropy(h(q),labels,label_smoothing=.05 if recipe!='drop' else 0.) for h in heads])
            loss=.2*torch.logsumexp(losses/.2,dim=0)
            loss+=F.cross_entropy(proto(q,labels),labels)
            loss+=.01*z.mean(0).square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if epoch%30==29:print('TRAIN',recipe,k,seed,epoch+1,float(loss.detach()),flush=True)
    return model.eval()


def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.15)
    device=torch.device('cuda:0');a.output.mkdir(parents=True,exist_ok=False)
    started=time.time()
    plan={'recipes':['smooth','drop','smoothdrop'],'lengths':[16,32,64,128],
          'width':2048,'selection_seed':0,'holdout_per_class':50,'split_seed':20261128,
          'confirmation_seeds':[0,1,2],'receiver_steps':1000,
          'selection':'one global recipe maximizing mean linear/MLP/cosine accuracy across all four lengths',
          'official_test_used_for_selection':False,'complete':False,'rows':[]}
    save(a.output/'plan.json',plan)
    raw=np.load(a.data/'F_train.npy').astype('f4');labels=np.load(a.data/'y_train.npy').astype('int64')
    rng=np.random.RandomState(20261128);validation=np.concatenate([rng.permutation(np.flatnonzero(labels==c))[:50] for c in range(100)])
    training=np.setdiff1d(np.arange(len(labels)),validation)
    np.savez(a.output/'selection_indices.npz',train=training,validation=validation)
    x,v=preprocess_pair(raw[training],raw[validation]);y,vy=labels[training],labels[validation]
    tx=torch.as_tensor(x,device=device);tv=torch.as_tensor(v,device=device);ty=torch.as_tensor(y,device=device)
    for recipe in plan['recipes']:
        for k in plan['lengths']:
            model=fit(tx,ty,k,recipe,0)
            train,test=codes(model,tx),codes(model,tv)
            scores=probes_tv(train,y,test,vy,steps=1000,seed=0)
            plan['rows'].append({'recipe':recipe,'bits':k,'scores':scores})
            save(a.output/'selection.json',plan)
            print('SELECT',recipe,k,scores,'elapsed',time.time()-started,flush=True)
            del model;torch.cuda.empty_cache()
    means={r:float(np.mean([v['scores'][m] for v in plan['rows'] if v['recipe']==r for m in ('linear','mlp','cosine')])) for r in plan['recipes']}
    winner=max(plan['recipes'],key=lambda r:means[r]);decision={'recipe':winner,'validation_means':means,'locked_at':time.time(),'official_test_opened':False}
    save(a.output/'decision.json',decision)
    del tx,tv,ty;torch.cuda.empty_cache()
    official=np.load(a.data/'F_val.npy').astype('f4');official_labels=np.load(a.data/'y_val.npy').astype('int64')
    x,v=preprocess_pair(raw,official);tx=torch.as_tensor(x,device=device);tv=torch.as_tensor(v,device=device);ty=torch.as_tensor(labels,device=device)
    result={'complete':False,'decision':decision,'rows':[],'protocol':plan}
    for seed in (0,1,2):
        for k in plan['lengths']:
            model=fit(tx,ty,k,winner,seed)
            train,test=codes(model,tx),codes(model,tv)
            tw,vw=[np.packbits(z>0,axis=1) for z in (train,test)]
            for wire,expected in ((tw,train),(vw,test)):
                if wire.shape[1]!=k//8 or not np.array_equal(np.unpackbits(wire,axis=1).astype('f4')*2-1,expected):raise ValueError('Wire mismatch')
            np.savez_compressed(a.output/f'wire-{k}-{seed}.npz',train_wire=tw,eval_wire=vw)
            torch.save(model.state_dict(),a.output/f'encoder-{k}-{seed}.pt')
            scores=probes_tv(train,labels,test,official_labels,steps=1000,seed=seed)
            result['rows'].append({'seed':seed,'bits':k,'scores':scores})
            save(a.output/'confirmation.json',result)
            print('CONFIRM',winner,k,seed,scores,flush=True)
            del model;torch.cuda.empty_cache()
    result['complete']=(len(result['rows'])==12 and len({(v['bits'],v['seed']) for v in result['rows']})==12 and all(np.isfinite(z) for v in result['rows'] for z in v['scores'].values()));result['elapsed_seconds']=time.time()-started
    save(a.output/'confirmation.json',result)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
