"""Remote-only source-label covariance normalization with source-only proxy selection."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ssc_review_prospective_20261127 import basis_for
from ssc_review_paired_geometry_20261127 import train as original_train,encode,search,linear_readout,fit_search,state_hash
from ssc_review_prospective_20261127 import Joint
from ssc_review_exact_search_20261127 import search as cosine_search

def save(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)

MODE=0

@torch.no_grad()
def basis(x,y,mode,seed):return basis_for(x,128,seed)

def train(x,y,basis,learned,classes,seed,masked):
 if MODE==0:return original_train(x,y,basis,learned,classes,seed,masked)
 torch.manual_seed(seed)
 rng=torch.Generator(device=x.device).manual_seed(seed+17001)
 order=hashlib.sha256();teacher=None
 if MODE==2:
  teacher=nn.Sequential(nn.Linear(768,1024),nn.GELU(),nn.Linear(1024,classes)).to(x.device)
  opt=torch.optim.AdamW(teacher.parameters(),lr=.003,weight_decay=.0001)
  for _ in range(30):
   permutation=torch.randperm(len(y),device=x.device,generator=rng);order.update(permutation.cpu().numpy().tobytes())
   for ids in permutation.split(4096):
    loss=F.cross_entropy(teacher(x[ids]),y[ids]);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  teacher.eval()
  with torch.no_grad():
   h=torch.cat([teacher[1](teacher[0](batch)) for batch in x.split(4096)])
   center=h.mean(0);u=basis_for(h-center,32,seed+11);del h
 torch.manual_seed(seed);model=Joint(basis,32).to(x.device)
 if teacher is not None:
  model.project[0].load_state_dict(teacher[0].state_dict())
  with torch.no_grad():model.project[2].weight.copy_(u.T);model.project[2].bias.copy_(-center@u)
  del teacher,u
 heads=nn.ModuleDict({'linear':nn.Linear(128,classes),'MLP':nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,classes)),'cosine':nn.Linear(128,classes,bias=False)}).to(x.device)
 initial=state_hash({'encoder':model,'heads':heads})
 def classify(q,labels):
  cosine=16*F.linear(F.normalize(q),F.normalize(heads['cosine'].weight))
  return (F.cross_entropy(heads['linear'](q),labels)+F.cross_entropy(heads['MLP'](q),labels)+F.cross_entropy(cosine,labels))/3
 if MODE in (2,3):
  with torch.no_grad():q,_=encode(x,basis,model);q[:,96:]=0
  if masked:q[:,:96]=0
  opt=torch.optim.AdamW(heads.parameters(),lr=.003,weight_decay=.0001)
  warm=torch.Generator(device=x.device).manual_seed(seed+39001);steps=0
  while steps<300:
   for ids in torch.randperm(len(y),device=x.device,generator=warm).split(4096):
    loss=classify(q[ids],y[ids]);opt.zero_grad(set_to_none=True);loss.backward();opt.step();steps+=1
    if steps==300:break
  del q
 opt=torch.optim.AdamW([*model.parameters(),*heads.parameters()],lr=.003,weight_decay=.0001)
 beta=np.random.RandomState(seed+770);aug=torch.Generator(device=x.device).manual_seed(seed+27001)
 epochs=30 if MODE==2 else 60
 for ep in range(epochs):
  permutation=torch.randperm(len(y),device=x.device,generator=rng);order.update(permutation.cpu().numpy().tobytes())
  for ids in permutation.split(4096):
   if MODE==1:
    lam=float(beta.beta(.1,.1));p=torch.randperm(len(ids),device=x.device,generator=aug)
    inputs=lam*x[ids]+(1-lam)*x[ids[p]]
    labels=lam*F.one_hot(y[ids],classes).to(x.dtype)+(1-lam)*F.one_hot(y[ids[p]],classes).to(x.dtype)
   else:inputs=x[ids];labels=y[ids]
   q,z=model(inputs)
   if masked:q=torch.cat((torch.zeros_like(q[:,:96]),q[:,96:]),1)
   loss=classify(q,labels);centered=z-z.mean(0);cov=centered.T@centered/len(z)
   loss+=.1*z.mean(0).square().mean()+(cov-torch.diag_embed(cov.diag())).square().mean()
   assert torch.isfinite(loss)
   opt.zero_grad(set_to_none=True);loss.backward();opt.step()
  if ep%20==19:print('INITIALIZATION TRAIN',MODE,seed,masked,ep+1,float(loss.detach()),flush=True)
 return model.eval(),{'initial_model_and_heads_sha256':initial,'all_epoch_row_orders_sha256':order.hexdigest(),'mode':MODE,'epochs':60,'head_warmup_steps':300 if MODE in (2,3) else 0}

def evaluate(x,y,sfit,pfit,squery,pquery,gallery,source,later,b,seed,method):
 sy=torch.as_tensor(np.searchsorted(source,y[sfit]),device=x.device);py=torch.as_tensor(np.searchsorted(later,y[pfit]),device=x.device)
 if method=='itq':model=None;profile=None
 else:model,profile=train(x[sfit],sy,b,32,len(source),seed,method=='masked')
 code,wire=encode(x,b,model)
 pred,head=linear_readout(code[sfit],sy,code[squery],len(source),seed)
 embedding,receiver=fit_search(code[pfit],py,code,len(later),seed,'mlp')
 ap,_=cosine_search(embedding[pquery],y[pquery],embedding[gallery],y[gallery],False,pquery,gallery)
 row={'source_linear':float((pred==np.searchsorted(source,y[squery])).mean()),'MLP_search_map':float(ap.mean())}
 return row

def main(a):
 global MODE
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.15)
 a.output.mkdir(parents=True,exist_ok=False);d=torch.device('cuda:0')
 f=np.load(a.data/'F_train.npy');y=np.load(a.data/'y_train.npy');v=np.load(a.data/'F_val.npy');vy=np.load(a.data/'y_val.npy')
 meta=json.loads((a.original/'causal_pairs/ImageNet100-seed-0/partition.json').read_text())
 source80=np.array(meta['source_classes']);rng=np.random.default_rng(20261128)
 shuffled=rng.permutation(source80);source=np.sort(shuffled[:60]);proxy=np.sort(shuffled[60:])
 allowed=np.flatnonzero(np.isin(y,source80));local=np.full(len(y),-1,dtype=int);local[allowed]=np.arange(len(allowed));labels=y[allowed]
 pool=np.array(meta['source_fit']);cal=np.array(meta['validation']['source'])
 sfit=local[pool[np.isin(y[pool],source)]];pfit=local[pool[np.isin(y[pool],proxy)]]
 sq=local[cal[np.isin(y[cal],source)]];pq=local[cal[np.isin(y[cal],proxy)]]
 gallery=local[np.concatenate([rng.permutation(pool[y[pool]==c])[:20] for c in source80])]
 raw=torch.as_tensor(f[allowed],device=d);mean=raw[sfit].mean(0);std=raw[sfit].std(0,unbiased=False).clamp_min(1e-6);x=(raw-mean)/std;x-=x[sfit].mean(0)
 sy=torch.as_tensor(np.searchsorted(source,labels[sfit]),device=d)
 selection={'complete':False,'classes_source':source.tolist(),'classes_proxy':proxy.tolist(),'candidate_modes':[0,1,2,3],'official_later_classes_used':False,'rows':[]}
 for shrink in (0,1,2,3):
  MODE=shrink
  b=basis(x[sfit],sy,shrink,0)
  row=evaluate(x,labels,sfit,pfit,sq,pq,gallery,source,proxy,b,0,'joint');row['mode']=shrink
  selection['rows'].append(row);save(a.output/'selection.json',selection);print('GEOMETRY SELECT',row,flush=True)
 base=selection['rows'][0]
 valid=[z for z in selection['rows'] if z['source_linear']>=base['source_linear'] and z['MLP_search_map']>=base['MLP_search_map']]
 winner=max(valid,key=lambda z:sum((z[m]-base[m])/(1-base[m]) for m in ('source_linear','MLP_search_map')))
 decision={'mode':winner['mode'],'source_only_proxy_selection':True,'official_later_classes_used':False,'locked_at':time.time()}
 save(a.output/'decision.json',decision)
 MODE=winner['mode']
 if winner['mode']==0:
  selection['complete']=True;save(a.output/'selection.json',selection);return
 del x,raw;torch.cuda.empty_cache()
 raw=torch.as_tensor(f,device=d);test_raw=torch.as_tensor(v,device=d)
 result={'complete':False,'decision':decision,'rows':[],'epochs':60,'width':1024,'allocation':'96 sketch +32 learned'}
 for seed in range(10):
  base=a.original/f'causal_pairs/ImageNet100-seed-{seed}';m=json.loads((base/'partition.json').read_text());old=torch.load(base/'joint-128-32.pt',map_location=d,weights_only=True)
  x=(raw-old['mean'])/old['std']-old['center'];test=(test_raw-old['mean'])/old['std']-old['center']
  sf=np.array(m['source_fit']);pf=np.array(m['later_fit']);sq=np.array(m['source_queries']);pq=np.array(m['later_queries']);gallery=np.array(m['gallery']);source=np.array(m['source_classes']);later=np.array(m['later_classes'])
  sy=torch.as_tensor(np.searchsorted(source,y[sf]),device=d);py=torch.as_tensor(np.searchsorted(later,y[pf]),device=d)
  b=old['basis'];profiles=[]
  for method in ('itq','joint','masked'):
   if method=='itq':model=None;profile=None
   else:model,profile=train(x[sf],sy,b,32,80,seed,method=='masked');profiles.append(profile)
   tc,tw=encode(x,b,model);vc,vw=encode(test,b,model)
   pred,head=linear_readout(tc[sf],sy,vc[sq],80,seed)
   sap,_=search(vc[sq],vy[sq],vc[gallery],vy[gallery],0 if method=='itq' else 32,4,2718,sq,gallery)
   tap,_=search(vc[pq],vy[pq],vc[gallery],vy[gallery],0 if method=='itq' else 32,4,2718,pq,gallery)
   emb,receiver=fit_search(tc[pf],py,vc,20,seed,'mlp');nap,_=cosine_search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery)
   row={'seed':seed,'method':method,'source_linear':float((pred==np.searchsorted(source,vy[sq])).mean()),'source_mixed_map':float(sap.mean()),'later_mixed_map':float(tap.mean()),'MLP_search_map':float(nap.mean()),'training':profile}
   np.savez_compressed(a.output/f'{method}-{seed}.npz',train_wire=tw,test_wire=vw,source_prediction=pred,source_ap=sap,later_ap=tap,neural_ap=nap)
   torch.save({'model':None if model is None else model.state_dict(),'basis':b,'mean':old['mean'],'std':old['std'],'center':old['center'],'source_head':head,'receiver':receiver},a.output/f'{method}-{seed}.pt')
   result['rows'].append(row);save(a.output/'result.json',result);print('GEOMETRY RESULT',seed,method,row['source_linear'],row['later_mixed_map'],row['MLP_search_map'],flush=True)
   del tc,vc,emb,model;torch.cuda.empty_cache()
  for key in ('initial_model_and_heads_sha256','all_epoch_row_orders_sha256'):assert profiles[0][key]==profiles[1][key]
  del x,test;torch.cuda.empty_cache()
 result['complete']=len(result['rows'])==30 and len({(v['seed'],v['method']) for v in result['rows']})==30
 save(a.output/'result.json',result)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
