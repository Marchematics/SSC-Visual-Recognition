"""Remote-only matched LLC+ITQ source/later search extension to strict-pair partitions0--9."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from ssc_residual_transfer import digest
from ssc_review_controls_20261127 import fit_llc,Projection
from ssc_review_paired_geometry_20261127 import search,select_weight,linear_readout,fit_search,TIES
from ssc_review_exact_search_20261127 import pack,search as cosine_search


@torch.no_grad()
def encode(x,basis,model):
    parts=[]
    for batch in x.split(256):
        n=len(batch)
        if n<256:batch=torch.cat((batch,torch.zeros((256-n,batch.shape[1]),device=x.device)),0)
        parts.append(torch.cat((torch.where(batch@basis[:,:128-model.net[-1].out_features]>=0,1.,-1.),torch.where(model(batch)>=0,1.,-1.)),1)[:n])
    code=torch.cat(parts);return code,pack(code)


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');a.output.mkdir(exist_ok=False)
    x,v=[torch.as_tensor(np.load(a.data/f'F_{tag}.npy',allow_pickle=False),device=d) for tag in ('train','val')]
    y,vy=[np.load(a.data/f'y_{tag}.npy',allow_pickle=False) for tag in ('train','val')]
    result={'complete':False,'rows':[],'runner_sha256':digest(Path(__file__)),
            'input_sha256':{str(a.data/f'{p}_{tag}.npy'):digest(a.data/f'{p}_{tag}.npy') for tag in ('train','val') for p in ('F','y')},
            'study':'same-allocation ITQ+LLC with the identical withheld-source rows,sketch,weights and fitted-search budget of strict-pair study'}
    for seed in range(a.seeds):
        base=a.run/f'causal_pairs/ImageNet100-seed-{seed}';meta=json.loads((base/'partition.json').read_text())
        ck=torch.load(base/'itq-128-32.pt',map_location=d,weights_only=True)
        train_raw=(x-ck['mean'])/ck['std']-ck['center'];test_raw=(v-ck['mean'])/ck['std']-ck['center']
        fits={g:np.array(meta[g+'_fit']) for g in ('source','later')};queries={g:np.array(meta[g+'_queries']) for g in ('source','later')}
        classes={g:np.array(meta[g+'_classes']) for g in ('source','later')};gallery=np.array(meta['gallery'])
        labels={g:torch.as_tensor(np.searchsorted(classes[g],y[fits[g]]),device=d) for g in ('source','later')}
        model,_=fit_llc(train_raw[fits['source']],labels['source'],80,a.learned,seed,60)
        train,tw=encode(train_raw,ck['basis'],model);code,vw=encode(test_raw,ck['basis'],model)
        distance=select_weight(train,y,{g:np.array(ids) for g,ids in meta['validation'].items()},np.array(meta['validation_gallery']),a.learned)
        distance['locked_unix']=time.time();(a.output/f'seed-{seed}_distance.json').write_text(json.dumps(distance,indent=2)+'\n')
        arrays={'train_wire':tw,'test_wire':vw};heads={};maps={}
        for group in ('source','later'):
            prediction,head=linear_readout(train[fits[group]],labels[group],code[queries[group]],len(classes[group]),seed)
            arrays[group+'_prediction']=prediction;arrays[group+'_labels']=np.searchsorted(classes[group],vy[queries[group]])
            heads[group]=head;maps[group+'_linear']=float((prediction==arrays[group+'_labels']).mean())
            aps=[]
            for tie in TIES:
                ap,_=search(code[queries[group]],vy[queries[group]],code[gallery],vy[gallery],a.learned,4,tie,queries[group],gallery);aps.append(ap)
            ap,_=search(code[queries[group]],vy[queries[group]],code[gallery],vy[gallery],a.learned,distance['selected_units'],2718,queries[group],gallery)
            arrays[group+'_ap_ties']=np.stack(aps);arrays[group+'_weighted_ap']=ap
            maps[group+'_mixed_map']=float(aps[0].mean());maps[group+'_weighted_map']=float(ap.mean())
        search_heads={}
        for kind in ('linear','MLP'):
            emb,head=fit_search(train[fits['later']],labels['later'],code,20,seed,kind.lower())
            ap,_=cosine_search(emb[queries['later']],vy[queries['later']],emb[gallery],vy[gallery],False,queries['later'],gallery)
            arrays[kind+'_search_ap']=ap;maps[kind+'_search_map']=float(ap.mean());search_heads[kind]=head
        state=a.output/f'seed-{seed}.pt';artifact=a.output/f'seed-{seed}.npz'
        torch.save({'model':model.state_dict(),'basis':ck['basis'],'mean':ck['mean'],'std':ck['std'],'center':ck['center'],
                    'linear_heads':heads,'search_heads':search_heads},state);np.savez_compressed(artifact,**arrays)
        result['rows'].append({'seed':seed,'method':'llc_split','bits':128,'allocation_learned':a.learned,**maps,
                               'distance':distance,'source_epochs':120,'checkpoint_sha256':digest(state),'npz_sha256':digest(artifact),
                               'partition_sha256':digest(base/'partition.json')})
        print('MATCHED HYBRID SEARCH',seed,maps,flush=True)
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    result['complete']=True;result['end_unix']=time.time();(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','run','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--learned',type=int,default=32);p.add_argument('--seeds',type=int,default=10)
    run(p.parse_args())
