"""Exact weighted Hamming search and strictly paired source training; remote only."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ssc_review_prospective_20261127 import Joint
from ssc_review_exact_search_20261127 import pack

UNITS=(0,1,2,4,8,16)
TIES=(2718,31415,90210)


def state_hash(modules):
    h=hashlib.sha256()
    for label,module in modules.items():
        for name,value in sorted(module.state_dict().items()):
            h.update((label+'/'+name).encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(x,y,basis,learned,classes,seed,masked):
    torch.manual_seed(seed)
    model=Joint(basis,learned).to(x.device);bits=basis.shape[1]
    heads=nn.ModuleDict({'linear':nn.Linear(bits,classes),'MLP':nn.Sequential(nn.Linear(bits,256),nn.GELU(),nn.Linear(256,classes)),
                         'cosine':nn.Linear(bits,classes,bias=False)}).to(x.device)
    initial=state_hash({'encoder':model,'heads':heads});order=hashlib.sha256()
    opt=torch.optim.AdamW([*model.parameters(),*heads.parameters()],lr=.003,weight_decay=.0001)
    rng=torch.Generator(device=x.device).manual_seed(seed+17001)
    for _ in range(60):
        permutation=torch.randperm(len(y),device=x.device,generator=rng)
        order.update(permutation.cpu().numpy().tobytes())
        for ids in permutation.split(4096):
            q,z=model(x[ids])
            if masked:q=torch.cat((torch.zeros_like(q[:,:bits-learned]),q[:,bits-learned:]),1)
            cosine=16*F.linear(F.normalize(q),F.normalize(heads['cosine'].weight))
            loss=(F.cross_entropy(heads['linear'](q),y[ids])+F.cross_entropy(heads['MLP'](q),y[ids])+F.cross_entropy(cosine,y[ids]))/3
            centered=z-z.mean(0);cov=centered.T@centered/len(z)
            loss+=.1*z.mean(0).square().mean()+(cov-torch.diag_embed(cov.diag())).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model.eval(),{'initial_model_and_heads_sha256':initial,'all_epoch_row_orders_sha256':order.hexdigest(),
                         'masked_sketch_during_source_training':masked,'epochs':60,'batch':4096,'lr':.003}


@torch.no_grad()
def encode(x,basis,model=None):
    pieces=[]
    for batch in x.split(256):
        n=len(batch)
        if n<256:batch=torch.cat((batch,torch.zeros((256-n,batch.shape[1]),device=x.device)),0)
        q=torch.where(batch@basis>=0,1.,-1.) if model is None else model(batch)[0]
        pieces.append(q[:n])
    signs=torch.cat(pieces);return signs,pack(signs)


@torch.no_grad()
def search(query,labels,gallery,glabels,learned,units=4,tie=2718,query_ids=None,gallery_ids=None):
    perm=np.random.default_rng(tie).permutation(len(gallery));g=gallery[perm]
    gy=torch.as_tensor(np.asarray(glabels)[perm],device=g.device);qy=torch.as_tensor(labels,device=g.device)
    gids=None if gallery_ids is None else np.asarray(gallery_ids)[perm]
    split=query.shape[1]-learned;rank=torch.arange(1,len(g)+1,device=g.device)
    aps=[];recalls=[]
    for start in range(0,len(query),128):
        q=query[start:start+128]
        score=4*(q[:,:split]@g[:,:split].T)+units*(q[:,split:]@g[:,split:].T)
        valid=torch.ones_like(score,dtype=torch.bool)
        if query_ids is not None:
            valid=torch.as_tensor(np.asarray(query_ids)[start:start+len(q),None]!=gids[None,:],device=g.device)
            score.masked_fill_(~valid,-torch.inf)
        if not torch.equal(score[valid],score[valid].round()):raise ValueError('Weighted score lost exact integer ties')
        order=score.argsort(dim=1,descending=True,stable=True)
        rel=(qy[start:start+len(q),None]==gy[order])&valid.gather(1,order)
        total=((qy[start:start+len(q),None]==gy[None,:])&valid).sum(1)
        if bool((total<1).any()):raise ValueError('No relevant gallery image')
        aps.append(((rel*rel.cumsum(1)/rank).sum(1)/total).cpu().numpy())
        recalls.append(torch.stack([rel[:,:k].any(1) for k in (1,5,10)],1).cpu().numpy())
    return np.concatenate(aps),np.concatenate(recalls)


def select_weight(train,y,groups,gallery,learned):
    rows={}
    for units in UNITS:
        values={}
        for name,ids in groups.items():
            ap,_=search(train[ids],y[ids],train[gallery],y[gallery],learned,units)
            values[name]=float(ap.mean())
        rows[str(units)]={**values,'balanced_mean':float(np.mean(list(values.values())))}
    selected=max(UNITS,key=lambda v:(rows[str(v)]['balanced_mean'],-abs(v-4),-v))
    return {'selected_units':selected,'sketch_units':4,'rows':rows,
            'policy':'maximize equal-weight mean validation mAP across two named label families; ties prefer uniform then smaller units'}


def linear_readout(train,y,test,classes,seed):
    torch.manual_seed(seed);mean=train.mean(0);std=train.std(0,unbiased=False).clamp_min(1e-6)
    x=(train-mean)/std;model=nn.Linear(train.shape[1],classes).to(train.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
    rng=torch.Generator(device=train.device).manual_seed(seed+999);steps=0
    while steps<1000:
        for ids in torch.randperm(len(y),device=train.device,generator=rng).split(4096):
            opt.zero_grad(set_to_none=True);F.cross_entropy(model(x[ids]),y[ids]).backward();opt.step();steps+=1
            if steps==1000:break
    model.eval()
    with torch.no_grad():pred=torch.cat([model((v-mean)/std).argmax(1) for v in test.split(8192)]).cpu().numpy()
    return pred,{'model':model.state_dict(),'mean':mean,'std':std,'classes':classes}


def fit_search(train,y,test,classes,seed,kind):
    torch.manual_seed(seed);d=train.device;mean=train.mean(0);std=train.std(0,unbiased=False).clamp_min(1e-6)
    x=(train-mean)/std
    model=(nn.Linear(train.shape[1],64) if kind=='linear' else nn.Sequential(nn.Linear(train.shape[1],256),nn.GELU(),nn.Linear(256,64))).to(d)
    clf=nn.Parameter(torch.randn(classes,64,device=d)*.01)
    opt=torch.optim.AdamW([*model.parameters(),clf],lr=.002,weight_decay=.0001)
    rng=torch.Generator(device=d).manual_seed(seed+499)
    for _ in range(60):
        for ids in torch.randperm(len(y),device=d,generator=rng).split(1024):
            q=F.normalize(model(x[ids]));labels=y[ids]
            loss=F.cross_entropy(12*q@F.normalize(clf).T,labels)
            sim=q@q.T/.12;eye=torch.eye(len(ids),dtype=torch.bool,device=d)
            positive=(labels[:,None]==labels[None,:])&~eye
            logp=sim-sim.masked_fill(eye,-1e9).logsumexp(1,keepdim=True)
            loss-=.5*((logp*positive).sum(1)/positive.sum(1).clamp_min(1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    model.eval()
    with torch.no_grad():embedding=torch.cat([model((v-mean)/std) for v in test.split(8192)])
    return embedding,{'model':model.state_dict(),'mean':mean,'std':std,'kind':kind}
