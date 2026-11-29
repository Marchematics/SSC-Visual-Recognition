"""Remote-only strict joint/masked control with linear and MLP source heads only."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ssc_residual_transfer import digest
from ssc_review_prospective_20261127 import Joint
from ssc_review_paired_geometry_20261127 import encode,search,linear_readout,state_hash


def train(x,y,basis,seed,masked):
    torch.manual_seed(seed);model=Joint(basis,32).to(x.device)
    heads=nn.ModuleDict({'linear':nn.Linear(128,80),'MLP':nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,80))}).to(x.device)
    initial=state_hash({'encoder':model,'heads':heads});order=hashlib.sha256()
    opt=torch.optim.AdamW([*model.parameters(),*heads.parameters()],lr=.003,weight_decay=.0001)
    rng=torch.Generator(device=x.device).manual_seed(seed+17001)
    for _ in range(60):
        permutation=torch.randperm(len(y),device=x.device,generator=rng);order.update(permutation.cpu().numpy().tobytes())
        for ids in permutation.split(4096):
            q,z=model(x[ids])
            if masked:q=torch.cat((torch.zeros_like(q[:,:96]),q[:,96:]),1)
            loss=sum(F.cross_entropy(head(q),y[ids]) for head in heads.values())/2
            c=z-z.mean(0);cov=c.T@c/len(c)
            loss+=.1*z.mean(0).square().mean()+(cov-torch.diag_embed(cov.diag())).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model.eval(),{'initial_model_and_heads_sha256':initial,'all_epoch_row_orders_sha256':order.hexdigest()}


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');a.output.mkdir(exist_ok=False)
    x,v=[torch.as_tensor(np.load(a.data/f'F_{tag}.npy',allow_pickle=False),device=d) for tag in ('train','val')]
    y,vy=[np.load(a.data/f'y_{tag}.npy',allow_pickle=False) for tag in ('train','val')]
    result={'complete':False,'rows':[],'runner_sha256':digest(Path(__file__)),
            'input_sha256':{str(a.data/f'{p}_{tag}.npy'):digest(a.data/f'{p}_{tag}.npy') for tag in ('train','val') for p in ('F','y')},
            'study':'No cosine source head;linear/MLP half-mean;strict identical init/order;96+32;ten class partitions'}
    for seed in range(10):
        base=a.run/f'causal_pairs/ImageNet100-seed-{seed}';meta=json.loads((base/'partition.json').read_text())
        ck=torch.load(base/'itq-128-32.pt',map_location=d,weights_only=True)
        tr=(x-ck['mean'])/ck['std']-ck['center'];te=(v-ck['mean'])/ck['std']-ck['center']
        sf=np.array(meta['source_fit']);sy=torch.as_tensor(np.searchsorted(meta['source_classes'],y[sf]),device=d)
        profiles=[]
        for name,masked in [('joint',False),('masked',True)]:
            model,profile=train(tr[sf],sy,ck['basis'],seed,masked);profiles.append(profile)
            train_code,tw=encode(tr,ck['basis'],model);code,vw=encode(te,ck['basis'],model)
            arrays={'train_wire':tw,'test_wire':vw};heads={};scores={}
            for group in ('source','later'):
                fit=np.array(meta[group+'_fit']);query=np.array(meta[group+'_queries']);classes=np.array(meta[group+'_classes'])
                labels=torch.as_tensor(np.searchsorted(classes,y[fit]),device=d)
                pred,head=linear_readout(train_code[fit],labels,code[query],len(classes),seed)
                ap,_=search(code[query],vy[query],code,vy,32,4,2718,query,np.arange(len(vy)))
                arrays[group+'_prediction']=pred;arrays[group+'_labels']=np.searchsorted(classes,vy[query]);arrays[group+'_ap']=ap
                scores[group+'_linear']=float((pred==arrays[group+'_labels']).mean());scores[group+'_mixed_map']=float(ap.mean());heads[group]=head
            prefix=a.output/f'{seed}-{name}';np.savez_compressed(str(prefix)+'.npz',**arrays)
            torch.save({'model':model.state_dict(),'basis':ck['basis'],'mean':ck['mean'],'std':ck['std'],'center':ck['center'],'heads':heads},str(prefix)+'.pt')
            result['rows'].append({'seed':seed,'method':name,**scores,'training':profile,
                                   'npz_sha256':digest(Path(str(prefix)+'.npz')),'checkpoint_sha256':digest(Path(str(prefix)+'.pt'))})
            (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('TWO HEAD CONTROL',seed,name,scores,flush=True)
        assert profiles[0]==profiles[1]
    result['complete']=True;result['end_unix']=time.time();(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','run','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
