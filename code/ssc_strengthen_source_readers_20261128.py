"""Remote-only fresh source readers on frozen archives; no encoder changes."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ssc_review_paired_geometry_20261127 import fit_search
from ssc_review_exact_search_20261127 import search

def classifier(train,y,test,classes,seed):
 torch.manual_seed(seed);mean=train.mean(0);std=train.std(0,unbiased=False).clamp_min(1e-6)
 a=(train-mean)/std;model=nn.Sequential(nn.Linear(train.shape[1],512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,classes)).to(train.device)
 opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
 g=torch.Generator(device=train.device).manual_seed(seed+999);step=0
 while step<1000:
  for ids in torch.randperm(len(y),device=train.device,generator=g).split(4096):
   loss=F.cross_entropy(model(a[ids]),y[ids]);opt.zero_grad(set_to_none=True);loss.backward();opt.step();step+=1
   if step==1000:break
 model.eval()
 with torch.no_grad():pred=torch.cat([model((p-mean)/std).argmax(1) for p in test.split(8192)]).cpu().numpy()
 return pred,{'model':model.state_dict(),'mean':mean,'std':std}

def main(a):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.15)
 a.output.mkdir(parents=True,exist_ok=False);d=torch.device('cuda:0')
 y=np.load(a.data/'y_train.npy');vy=np.load(a.data/'y_val.npy');raw=torch.as_tensor(np.load(a.data/'F_train.npy'),device=d);test_raw=torch.as_tensor(np.load(a.data/'F_val.npy'),device=d)
 r={'complete':False,'first_seed':a.first,'last_seed_exclusive':a.last,'rows':[],'source_classifier_steps':1000,'source_search_epochs':60,'encoders_refitted':False}
 for seed in range(a.first,a.last):
  meta=json.loads((a.original/f'causal_pairs/ImageNet100-seed-{seed}/partition.json').read_text())
  state=torch.load(a.original/f'causal_pairs/ImageNet100-seed-{seed}/joint-128-32.pt',map_location=d,weights_only=True)
  sf=np.array(meta['source_fit']);pf=np.array(meta['later_fit']);sq=np.array(meta['source_queries']);pq=np.array(meta['later_queries']);gallery=np.array(meta['gallery']);source=np.array(meta['source_classes']);later=np.array(meta['later_classes'])
  sy=torch.as_tensor(np.searchsorted(source,y[sf]),device=d);py=torch.as_tensor(np.searchsorted(later,y[pf]),device=d)
  for method in ('joint_mix','llc_mix','float'):
   if method=='float':
    train=(raw-state['mean'])/state['std']-state['center'];code=(test_raw-state['mean'])/state['std']-state['center']
   else:
    path=a.joint/f'joint-{seed}.npz' if method=='joint_mix' else a.controls/f'llc_mix-{seed}.npz'
    with np.load(path,allow_pickle=False) as z:train=torch.as_tensor(np.unpackbits(z['train_wire'],axis=1).astype('f4')*2-1,device=d);code=torch.as_tensor(np.unpackbits(z['test_wire'],axis=1).astype('f4')*2-1,device=d)
   pred,head=classifier(train[sf],sy,code[sq],80,seed)
   emb,source_head=fit_search(train[sf],sy,code,80,seed,'mlp')
   ap,_=search(emb[sq],vy[sq],emb[gallery],vy[gallery],False,sq,gallery)
   row={'seed':seed,'method':method,'source_mlp':float((pred==np.searchsorted(source,vy[sq])).mean()),'source_neural_map':float(ap.mean())}
   arrays={'source_prediction':pred,'source_neural_ap':ap};states={'source_classifier':head,'source_search':source_head}
   if method=='float':
    emb,later_head=fit_search(train[pf],py,code,20,seed,'mlp');lap,_=search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery)
    row['later_neural_map']=float(lap.mean());arrays['later_neural_ap']=lap;states['later_search']=later_head
   np.savez_compressed(a.output/f'{method}-{seed}.npz',**arrays);torch.save(states,a.output/f'{method}-{seed}.pt')
   r['rows'].append(row);(a.output/'result.json').write_text(json.dumps(r,indent=2)+'\n');print('SOURCE READERS',row,flush=True)
   del train,code,emb;torch.cuda.empty_cache()
 r['complete']=len(r['rows'])==3*(a.last-a.first) and len({(v['method'],v['seed']) for v in r['rows']})==3*(a.last-a.first);(a.output/'result.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--joint',type=Path,required=True);p.add_argument('--controls',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--first',type=int,required=True);p.add_argument('--last',type=int,required=True);main(p.parse_args())
