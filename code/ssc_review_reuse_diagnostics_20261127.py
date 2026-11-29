"""Remote-only ten-partition search adaptation, frozen-block diagnostics and server query costs."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ssc_residual_transfer import digest
from ssc_review_paired_geometry_20261127 import fit_search
from ssc_review_exact_search_20261127 import search as cosine_search


def head_model(record,device):
    model=(nn.Linear(128,64) if record['kind']=='linear' else nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,64))).to(device)
    model.load_state_dict(record['model']);return model.eval()


@torch.no_grad()
def block_rank(code,y,query,gallery):
    perm=np.random.default_rng(2718).permutation(len(gallery));g=gallery[perm]
    gy=torch.as_tensor(y[g],device=code.device);rank=torch.arange(1,len(g)+1,device=code.device)
    aps=[];neighbors=[]
    for part in np.array_split(query,max(1,(len(query)+127)//128)):
        score=code[part]@code[g].T;valid=torch.as_tensor(part[:,None]!=g[None,:],device=code.device)
        score.masked_fill_(~valid,-torch.inf);order=score.argsort(dim=1,descending=True,stable=True)
        rel=(torch.as_tensor(y[part],device=code.device)[:,None]==gy[order])&valid.gather(1,order)
        total=((torch.as_tensor(y[part],device=code.device)[:,None]==gy[None,:])&valid).sum(1)
        aps.append(((rel*rel.cumsum(1)/rank).sum(1)/total).cpu().numpy());neighbors.append(g[order[:,0].cpu().numpy()])
    return np.concatenate(aps),np.concatenate(neighbors)


def query_costs(wire,head,query_ids,device):
    model=head_model(head,device);mean,std=head['mean'],head['std']
    torch.cuda.synchronize();begin=time.perf_counter()
    raw=torch.as_tensor(np.unpackbits(wire,axis=1).astype('f4')*2-1,device=device)
    torch.cuda.synchronize();unpack_ms=(time.perf_counter()-begin)*1000
    torch.cuda.synchronize();begin=time.perf_counter()
    with torch.no_grad():embedded=F.normalize(model((raw-mean)/std),dim=1)
    torch.cuda.synchronize();build_ms=(time.perf_counter()-begin)*1000
    measurements={}
    for mode in ('direct','neural_cached','neural_reproject_gallery'):
        values=[]
        for i,idx in enumerate(list(query_ids[:20])+list(query_ids[:200])):
            torch.cuda.synchronize();start=time.perf_counter()
            q=torch.as_tensor(np.unpackbits(wire[idx:idx+1],axis=1).astype('f4')*2-1,device=device)
            with torch.no_grad():
                if mode=='direct':scores=(q@raw.T).flatten()
                else:
                    target=embedded if mode=='neural_cached' else F.normalize(model((raw-mean)/std),dim=1)
                    scores=(F.normalize(model((q-mean)/std),dim=1)@target.T).flatten()
                scores[idx]=-torch.inf
                order=scores.argsort(descending=True,stable=True).cpu().numpy()
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            assert len(order)==len(wire)
            if i>=20:values.append(elapsed)
        measurements[mode]={'mean_ms':float(np.mean(values)),'median_ms':float(np.median(values)),
                            'p95_ms':float(np.quantile(values,.95)),'timed_queries':len(values),'warmup_queries':20}
    return {'archive_images':len(wire),'archive_bits':128,'query_interface':'16CPUbytes -> unpack/transfer -> optionalhead -> fullstablegalleryranking -> CPUids;senderbackboneexcluded',
            'gallery_unpack_and_upload_ms':unpack_ms,'neural_gallery_projection_ms':build_ms,
            'transient_decoded_sign_bytes':raw.numel()*raw.element_size(),
            'optional_64D_float32_cache_bytes':embedded.numel()*embedded.element_size(),
            'persistent_cache_in_experiment':False,'timings':measurements,
            'scope':'one frozen seed0neuralhead and5000imagegallery,sharedRTX4090,2CPUthreads;descriptivecomponentcase'}


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');a.output.mkdir(exist_ok=False)
    original=json.loads((a.run/'causal_summary.json').read_text());baseline=json.loads((a.run/'allocation32_summary.json').read_text())
    assert original['verified_complete'] and baseline['verified_complete']
    y=np.load(a.data/'y_train.npy',allow_pickle=False);vy=np.load(a.data/'y_val.npy',allow_pickle=False)
    result={'complete':False,'search_rows':[],'block_rows':[],'runner_sha256':digest(Path(__file__)),
            'causal_summary_sha256':digest(a.run/'causal_summary.json'),'allocation_summary_sha256':digest(a.run/'allocation32_summary.json'),
            'label_hashes':{str(a.data/f'y_{tag}.npy'):digest(a.data/f'y_{tag}.npy') for tag in ('train','val')}}
    def save():(a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    for seed in range(10):
        base=a.run/f'causal_pairs/ImageNet100-seed-{seed}';meta=json.loads((base/'partition.json').read_text())
        query=np.array(meta['later_queries']);fit=np.array(meta['later_fit']);gallery=np.array(meta['gallery'])
        labels=torch.as_tensor(np.searchsorted(meta['later_classes'],y[fit]),device=d)
        for method in ('itq','joint','masked'):
            stem=f'{method}-128-32';path=base/(stem+'.npz');ck=torch.load(base/(stem+'.pt'),map_location=d,weights_only=True)
            with np.load(path,allow_pickle=False) as z:
                train=torch.as_tensor(np.unpackbits(z['train_wire'],axis=1).astype('f4')*2-1,device=d)
                code=torch.as_tensor(np.unpackbits(z['test_wire'],axis=1).astype('f4')*2-1,device=d)
                wire=z['test_wire'].copy();old={k:z[k].copy() for k in ('linear_search_ap','MLP_search_ap') if k in z}
            heads={};arrays={};scores={}
            for kind in ('linear','MLP'):
                if seed<3:
                    record=ck['search_heads'][kind];model=head_model(record,d)
                    with torch.no_grad():emb=torch.cat([model((p-record['mean'])/record['std']) for p in code.split(8192)])
                else:emb,record=fit_search(train[fit],labels,code,20,seed,kind.lower())
                ap,_=cosine_search(emb[query],vy[query],emb[gallery],vy[gallery],False,query,gallery)
                if seed<3:np.testing.assert_allclose(ap,old[kind+'_search_ap'],rtol=0,atol=2e-7)
                heads[kind]=record;arrays[kind+'_search_ap']=ap;scores[kind+'_search_map']=float(ap.mean())
            prefix=a.output/f'{seed}-{method}';torch.save(heads,str(prefix)+'.pt');np.savez_compressed(str(prefix)+'.npz',**arrays)
            row=next(v for v in original['rows'] if v['dataset']=='ImageNet-100' and v['seed']==seed and v['method']==method and (method=='itq' or v['allocation_learned']==32))
            result['search_rows'].append({'seed':seed,'method':method,'source_artifact':str(path.relative_to(a.run)),
                 'source_artifact_sha256':digest(path),**{k:row[k] for k in ('source_linear','later_linear','source_mixed_map','later_mixed_map')},
                 **scores,'npz_sha256':digest(Path(str(prefix)+'.npz')),'checkpoint_sha256':digest(Path(str(prefix)+'.pt'))})
            if seed==0 and method=='joint':result['query_costs']=query_costs(wire,heads['MLP'],query,d)
            if method!='itq':
                block_arrays={};block_rows=[]
                for view,sl in [('sketch',slice(0,96)),('learned',slice(96,128)),('full',slice(0,128))]:
                    selected=code[:,sl]
                    for group in ('source','later'):
                        qids=np.array(meta[group+'_queries']);ap,near=block_rank(selected,vy,qids,gallery)
                        correct=vy[near]==vy[qids];source_neighbor=np.isin(vy[near],meta['source_classes'])
                        block_arrays[view+'_'+group+'_ap']=ap;block_arrays[view+'_'+group+'_neighbor']=near
                        block_rows.append({'seed':seed,'method':method,'view':view,'group':group,'mixed_map':float(ap.mean()),
                             'correct_neighbor':float(correct.mean()),'wrong_source_neighbor':float((source_neighbor&~correct).mean()),
                             'wrong_later_neighbor':float((~source_neighbor&~correct).mean())})
                artifact=a.output/f'{seed}-{method}-blocks.npz';np.savez_compressed(artifact,**block_arrays)
                for row in block_rows:row['artifact_sha256']=digest(artifact)
                result['block_rows']+=block_rows
            save();print('EXTENDED REUSE',seed,method,scores,flush=True)
    for row in baseline['rows']:
        result['search_rows'].append({'seed':row['seed'],'method':'llc_split',
                                      **{k:row[k] for k in ('source_linear','later_linear','source_mixed_map','later_mixed_map','linear_search_map','MLP_search_map')}})
    result['complete']=True;result['end_unix']=time.time();save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','run','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
