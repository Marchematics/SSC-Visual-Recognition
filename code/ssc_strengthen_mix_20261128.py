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
    torch.manual_seed(seed)
    model=Hash(x.shape[1],k,hidden=2048).to(x.device)
    book=nn.Parameter(torch.randn(100,k,device=x.device)*.01)
    # Epoch order is unchanged; augmentation uses independent random streams.
    rng=torch.Generator(device=x.device).manual_seed(seed)
    aug=torch.Generator(device=x.device).manual_seed(seed+17002)
    beta=np.random.RandomState(seed+809)
    alpha={'mix01':.1,'mix02':.2,'mix04':.4}[recipe]
    opt=torch.optim.AdamW([*model.parameters(),book],lr=.003,weight_decay=.0001)
    target=None
    for epoch in range(120):
        if epoch==60:
            target=torch.where(book.detach()>=0,1.,-1.)
            opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
        for ids in torch.randperm(len(y),device=x.device,generator=rng).split(4096):
            if target is None:
                _,z=model(x[ids]);code=torch.where(book>=0,1.,-1.).detach()+book-book.detach()
                loss=F.cross_entropy(z@code.T,y[ids])
            else:
                lam=float(beta.beta(alpha,alpha));perm=torch.randperm(len(ids),device=x.device,generator=aug)
                mixed=lam*x[ids]+(1-lam)*x[ids[perm]]
                soft=lam*target[y[ids]]+(1-lam)*target[y[ids[perm]]]
                _,z=model(mixed);loss=F.binary_cross_entropy_with_logits(z,(soft+1)/2)
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if epoch%30==29:print('MIX TRAIN',recipe,k,seed,epoch+1,float(loss.detach()),flush=True)
    return model.eval()


def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.15)
    device=torch.device('cuda:0');a.output.mkdir(parents=True,exist_ok=False)
    started=time.time()
    plan={'recipes':['mix01','mix02','mix04'],'lengths':[16,32,64,128],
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
