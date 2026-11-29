"""Remote-only code-space interpolation and equally augmented LLC controls."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ssc_review_prospective_20261127 import Joint
from ssc_review_controls_20261127 import Projection,ste
from ssc_review_paired_geometry_20261127 import encode,search,linear_readout,fit_search
from ssc_review_allocation_controls_20261127 import encode as hybrid_encode
from ssc_review_exact_search_20261127 import search as cosine_search

def fit(x,y,basis,seed,method):
 torch.manual_seed(seed);g=torch.Generator(device=x.device).manual_seed(seed+17001 if method=='code_mix' else seed)
 aug=torch.Generator(device=x.device).manual_seed(seed+27001 if method=='code_mix' else seed+17002);beta=np.random.RandomState(seed+770 if method=='code_mix' else seed+809)
 if method=='code_mix':
  model=Joint(basis,32).to(x.device)
  heads=nn.ModuleDict({'linear':nn.Linear(128,80),'MLP':nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,80)),'cosine':nn.Linear(128,80,bias=False)}).to(x.device)
  opt=torch.optim.AdamW([*model.parameters(),*heads.parameters()],lr=.003,weight_decay=.0001)
  for epoch in range(60):
   for ids in torch.randperm(len(y),device=x.device,generator=g).split(4096):
    lam=float(beta.beta(.1,.1));p=torch.randperm(len(ids),device=x.device,generator=aug)
    q,z=model(x[ids]);q=lam*q+(1-lam)*q[p]
    labels=lam*F.one_hot(y[ids],80).to(x.dtype)+(1-lam)*F.one_hot(y[ids[p]],80).to(x.dtype)
    cosine=16*F.linear(F.normalize(q),F.normalize(heads['cosine'].weight))
    loss=(F.cross_entropy(heads['linear'](q),labels)+F.cross_entropy(heads['MLP'](q),labels)+F.cross_entropy(cosine,labels))/3
    centered=z-z.mean(0);cov=centered.T@centered/len(z);loss+=.1*z.mean(0).square().mean()+(cov-torch.diag_embed(cov.diag())).square().mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   if epoch%30==29:print('AUG CONTROL TRAIN',method,seed,epoch+1,float(loss.detach()),flush=True)
 else:
  model=Projection(768,32).to(x.device);book=nn.Parameter(torch.randn(80,32,device=x.device)*.01)
  opt=torch.optim.AdamW([*model.parameters(),book],lr=.003,weight_decay=.0001)
  target=None
  for epoch in range(120):
   if epoch==60:target=torch.where(book.detach()>=0,1.,-1.);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
   for ids in torch.randperm(len(y),device=x.device,generator=g).split(4096):
    if target is None:loss=F.cross_entropy(model(x[ids])@ste(book).T,y[ids])
    else:
     lam=float(beta.beta(.1,.1));p=torch.randperm(len(ids),device=x.device,generator=aug)
     mix=lam*x[ids]+(1-lam)*x[ids[p]];soft=lam*target[y[ids]]+(1-lam)*target[y[ids[p]]]
     loss=F.binary_cross_entropy_with_logits(model(mix),(soft+1)/2)
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
   if epoch%30==29:print('AUG CONTROL TRAIN',method,seed,epoch+1,float(loss.detach()),flush=True)
 return model.eval()

def main(a):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.15)
 a.output.mkdir(parents=True,exist_ok=False);d=torch.device('cuda:0')
 raw=torch.as_tensor(np.load(a.data/'F_train.npy'),device=d);test_raw=torch.as_tensor(np.load(a.data/'F_val.npy'),device=d);y=np.load(a.data/'y_train.npy');vy=np.load(a.data/'y_val.npy')
 r={'complete':False,'alpha':.1,'rows':[],'receiver_steps':1000,'search_epochs':60}
 for seed in range(10):
  meta=json.loads((a.original/f'causal_pairs/ImageNet100-seed-{seed}/partition.json').read_text());old=torch.load(a.original/f'causal_pairs/ImageNet100-seed-{seed}/joint-128-32.pt',map_location=d,weights_only=True)
  x=(raw-old['mean'])/old['std']-old['center'];test=(test_raw-old['mean'])/old['std']-old['center'];basis=old['basis']
  sf=np.array(meta['source_fit']);pf=np.array(meta['later_fit']);sq=np.array(meta['source_queries']);pq=np.array(meta['later_queries']);gallery=np.array(meta['gallery']);source=np.array(meta['source_classes']);later=np.array(meta['later_classes'])
  sy=torch.as_tensor(np.searchsorted(source,y[sf]),device=d);py=torch.as_tensor(np.searchsorted(later,y[pf]),device=d)
  for method in ('code_mix','llc_mix'):
   model=fit(x[sf],sy,basis,seed,method)
   tc,tw=encode(x,basis,model) if method=='code_mix' else hybrid_encode(x,basis,model)
   vc,vw=encode(test,basis,model) if method=='code_mix' else hybrid_encode(test,basis,model)
   pred,head=linear_readout(tc[sf],sy,vc[sq],80,seed)
   sap,_=search(vc[sq],vy[sq],vc[gallery],vy[gallery],32,4,2718,sq,gallery);tap,_=search(vc[pq],vy[pq],vc[gallery],vy[gallery],32,4,2718,pq,gallery)
   emb,receiver=fit_search(tc[pf],py,vc,20,seed,'mlp');nap,_=cosine_search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery)
   row={'seed':seed,'method':method,'source_linear':float((pred==np.searchsorted(source,vy[sq])).mean()),'source_mixed_map':float(sap.mean()),'later_mixed_map':float(tap.mean()),'MLP_search_map':float(nap.mean())}
   np.savez_compressed(a.output/f'{method}-{seed}.npz',train_wire=tw,test_wire=vw,source_prediction=pred,source_ap=sap,later_ap=tap,neural_ap=nap)
   torch.save({'model':model.state_dict(),'basis':basis,'mean':old['mean'],'std':old['std'],'center':old['center'],'source_head':head,'receiver':receiver},a.output/f'{method}-{seed}.pt')
   r['rows'].append(row);(a.output/'result.json').write_text(json.dumps(r,indent=2)+'\n');print('AUG CONTROL RESULT',row,flush=True)
   del model,tc,vc,emb;torch.cuda.empty_cache()
  del x,test;torch.cuda.empty_cache()
 r['complete']=len(r['rows'])==20 and len({(v['method'],v['seed']) for v in r['rows']})==20;(a.output/'result.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
