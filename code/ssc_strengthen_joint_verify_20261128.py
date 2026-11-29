"""Remote-only encoder, classifier and direct/neural search replay of fixed archives."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ssc_review_prospective_20261127 import Joint
from ssc_review_controls_20261127 import Projection
from ssc_review_paired_geometry_20261127 import encode,search
from ssc_review_allocation_controls_20261127 import encode as hybrid_encode
from ssc_review_exact_search_20261127 import search as cosine_search

def main(a):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.15)
 d=torch.device('cuda:0');raw=torch.as_tensor(np.load(a.data/'F_train.npy'),device=d);test_raw=torch.as_tensor(np.load(a.data/'F_val.npy'),device=d);vy=np.load(a.data/'y_val.npy')
 r={'complete':False,'rows':[]}
 for seed in range(10):
  meta=json.loads((a.original/f'causal_pairs/ImageNet100-seed-{seed}/partition.json').read_text());sq=np.array(meta['source_queries']);pq=np.array(meta['later_queries']);gallery=np.array(meta['gallery'])
  for name,root,stem in [('joint',a.joint,f'joint-{seed}'),('masked',a.joint,f'masked-{seed}'),('code_mix',a.controls,f'code_mix-{seed}'),('llc_mix',a.controls,f'llc_mix-{seed}')]:
   ck=torch.load(root/(stem+'.pt'),map_location=d,weights_only=True)
   x=(raw-ck['mean'])/ck['std']-ck['center'];test=(test_raw-ck['mean'])/ck['std']-ck['center']
   model=Projection(768,32).to(d) if name=='llc_mix' else Joint(ck['basis'],32).to(d)
   model.load_state_dict(ck['model']);model.eval()
   tc,tw=hybrid_encode(x,ck['basis'],model) if name=='llc_mix' else encode(x,ck['basis'],model)
   vc,vw=hybrid_encode(test,ck['basis'],model) if name=='llc_mix' else encode(test,ck['basis'],model)
   with np.load(root/(stem+'.npz'),allow_pickle=False) as saved:
    assert tw.dtype==vw.dtype==np.uint8 and tw.shape[1]==vw.shape[1]==16
    assert np.array_equal(tw,saved['train_wire']) and np.array_equal(vw,saved['test_wire'])
    head=nn.Linear(128,80).to(d);record=ck['source_head'];head.load_state_dict(record['model']);head.eval()
    with torch.no_grad():pred=head((vc[sq]-record['mean'])/record['std']).argmax(1).cpu().numpy()
    assert np.array_equal(pred,saved['source_prediction'])
    for query,key in [(sq,'source_ap'),(pq,'later_ap')]:
     ap,_=search(vc[query],vy[query],vc[gallery],vy[gallery],32,4,2718,query,gallery);np.testing.assert_allclose(ap,saved[key],atol=2e-7,rtol=0)
    record=ck['receiver'];receiver=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,64)).to(d);receiver.load_state_dict(record['model']);receiver.eval()
    with torch.no_grad():emb=receiver((vc-record['mean'])/record['std'])
    ap,_=cosine_search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery);np.testing.assert_allclose(ap,saved['neural_ap'],atol=2e-7,rtol=0)
   r['rows'].append({'seed':seed,'method':name,'saved_bytes_match':True,'source_classifier_replayed':True,'direct_search_replayed':True,'neural_search_replayed':True})
   (a.joint/'verification.json').write_text(json.dumps(r,indent=2)+'\n');print('ARCHIVE VERIFIED',seed,name,flush=True)
   del x,test,tc,vc,model,emb;torch.cuda.empty_cache()
 r['complete']=len(r['rows'])==40 and len({(v['seed'],v['method']) for v in r['rows']})==40;(a.joint/'verification.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--joint',type=Path,required=True);p.add_argument('--controls',type=Path,required=True);main(p.parse_args())
