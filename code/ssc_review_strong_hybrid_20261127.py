"""Remote-only eight-way source/later Pareto across the ten frozen class splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ssc_residual_transfer import Encoder, message, train_encoder, receiver, digest, binary
from ssc_review_controls_20261127 import Projection, fit_llc, fit_independent, encode
from ssc_review_exact_search_20261127 import search, pack
from ssc_review_existing_summary_20261127 import paired
from ssc_target_metric_replay import fit as fit_search

METHODS = ('itq','supervised','split','independent','llc','llc_split','split16','split32')


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25)
    d = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    result = {'complete':False,'methods':METHODS,'seeds':[], 'bits':128,
              'search':'exact integer Hamming, gallery permutation2718, stable ties',
              'runner_sha256':digest(Path(__file__))}
    for seed in range(10):
        base = (a.archive/'replay/fixed'/f'unseen-{seed}' if seed<3 else
                a.run/'stability'/f'seed-{seed}')
        previous = json.loads((base/'result.json').read_text())
        if not previous['complete']:
            raise ValueError('Incomplete reference partition')
        source, target = previous['train_class_ids'], previous['test_class_ids']
        ck = torch.load(base/'itq.pt', map_location=d, weights_only=True)
        state = tuple(ck['encoder'][key] for key in ('center','pca','rotated'))
        x,v = [torch.as_tensor(np.load(a.data/f'F_{tag}.npy',allow_pickle=False),device=d)
               for tag in ('train','val')]
        y,vy = [np.load(a.data/f'y_{tag}.npy',allow_pickle=False) for tag in ('train','val')]
        for tag in ('train','val'):
            if [digest(a.data/f'{p}_{tag}.npy') for p in ('F','y')] != previous['input_hashes'][tag]:
                raise ValueError('Feature or label hash changed')
        x,v = (x-ck['mean'])/ck['std'], (v-ck['mean'])/ck['std']
        sm,tm = np.isin(y,source),np.isin(y,target)
        sv,tv = np.isin(vy,source),np.isin(vy,target)
        sy = torch.as_tensor(np.searchsorted(source,y[sm]),device=d)
        ty = torch.as_tensor(np.searchsorted(target,y[tm]),device=d)
        row = {'seed':seed,'source_classes':source,'target_classes':target,'rows':{}}
        values = {}
        original_pred = receiver(x[sm],sy,v[sv],80,seed,1000,'linear')
        original_target = receiver(x[tm],ty,v[tv],20,seed,1000,'linear')
        original_map,_ = search(v[tv],vy[tv],v,vy,False,np.flatnonzero(tv),np.arange(len(vy)))
        row['reference']={'source_linear':float((original_pred==np.searchsorted(source,vy[sv])).mean()),
                          'target_linear':float((original_target==np.searchsorted(target,vy[tv])).mean()),
                          'mixed_map':float(original_map.mean())}
        for method in METHODS:
            if method in ('itq','supervised','split'):
                model = Encoder(768,method,state).to(d)
                model.load_state_dict(torch.load(base/f'{method}.pt',map_location=d,
                                                 weights_only=True)['encoder'],strict=True)
                model.eval()
                source_train,_ = message(model,x[sm])
                target_train,tw = message(model,x[tm])
                train = torch.empty((len(x),128),device=d)
                train[sm],train[tm] = source_train,target_train
                target_code,vw_target = message(model,v[tv])
                source_code,_ = message(model,v[sv])
                test = torch.empty((len(v),128),device=d)
                test[tv],test[sv] = target_code,source_code
                with np.load(base/f'{method}.npz',allow_pickle=False) as old:
                    if not np.array_equal(tw,old['train_wire']) or not np.array_equal(vw_target,old['eval_wire']):
                        raise ValueError('Frozen target query message changed')
            elif method in ('split16','split32'):
                model = train_encoder(x[sm],sy,method,state,seed,60,nclass=80)
                source_train,_ = message(model,x[sm])
                target_train,tw = message(model,x[tm])
                train = torch.empty((len(x),128),device=d)
                train[sm],train[tm] = source_train,target_train
                target_code,_ = message(model,v[tv])
                source_code,_ = message(model,v[sv])
                test = torch.empty((len(v),128),device=d)
                test[tv],test[sv] = target_code,source_code
            else:
                if method=='independent' and seed<3:
                    model = Projection(768,64).to(d)
                    model.load_state_dict(torch.load(a.run/'heldout'/f'seed-{seed}/independent.pt',
                                                     map_location=d,weights_only=True)['model'])
                elif method=='llc' and seed<3:
                    model = Projection(768,128).to(d)
                    model.load_state_dict(torch.load(a.run/'heldout'/f'seed-{seed}/llc.pt',
                                                     map_location=d,weights_only=True)['model'])
                elif method=='independent':
                    model = fit_independent(x[sm]-state[0],sy,80,seed,60)
                else:
                    bits = 64 if method=='llc_split' else 128
                    model,_ = fit_llc(x[sm]-state[0],sy,80,bits,seed,60)
                model.eval()
                mode = 'independent' if method in ('independent','llc_split') else 'llc'
                source_train,_ = encode(model,x[sm]-state[0],mode,state[2],80)
                target_train,tw = encode(model,x[tm]-state[0],mode,state[2],80)
                train = torch.empty((len(x),128),device=d)
                train[sm],train[tm] = source_train,target_train
                target_code,_ = encode(model,v[tv]-state[0],mode,state[2],80)
                source_code,_ = encode(model,v[sv]-state[0],mode,state[2],80)
                test = torch.empty((len(v),128),device=d)
                test[tv],test[sv] = target_code,source_code
                if method=='independent' and seed<3:
                    with np.load(a.run/'heldout'/f'seed-{seed}/independent.npz',allow_pickle=False) as old:
                        if not np.array_equal(tw,old['train_wire']) or not np.array_equal(pack(target_code),old['eval_wire']):
                            raise ValueError('Independent query bytes changed')
            prediction = receiver(train[sm],sy,test[sv],80,seed,1000,'linear')
            target_prediction = receiver(train[tm],ty,test[tv],20,seed,1000,'linear')
            mixed,recall = search(test[tv],vy[tv],test,vy,True,
                                  np.flatnonzero(tv),np.arange(len(vy)))
            filtered,_ = search(test[tv],vy[tv],test[tv],vy[tv],True,
                                 np.flatnonzero(tv),np.flatnonzero(tv))
            values[method] = mixed
            scores = {'source_linear':float((prediction==np.searchsorted(source,vy[sv])).mean()),
                      'target_linear':float((target_prediction==np.searchsorted(target,vy[tv])).mean()),
                      'mixed_map':float(mixed.mean()),'target_only_map':float(filtered.mean()),
                      'recall':recall.mean(0).tolist()}
            artifact = a.output/f'{method}-{seed}.npz'
            raw = {'source_prediction':prediction,'source_labels':np.searchsorted(source,vy[sv]),
                   'target_prediction':target_prediction,'target_labels':np.searchsorted(target,vy[tv]),
                   'mixed_ap':mixed,'target_only_ap':filtered,'eval_wire':pack(test)}
            if method=='llc_split' and seed<3:
                for kind in ('linear','mlp'):
                    embedding = fit_search(train[tm],ty,test,20,seed,kind)
                    ap,_ = search(embedding[tv],vy[tv],embedding,vy,False,
                                  np.flatnonzero(tv),np.arange(len(vy)))
                    raw[kind+'_search_ap']=ap
                    scores[kind+'_search_map']=float(ap.mean())
            np.savez_compressed(artifact,**raw)
            row['rows'][method] = {**scores,'sha256':digest(artifact)}
            torch.save({'model':model.state_dict(),'method':method,'mean':ck['mean'],
                        'std':ck['std'],'basis':state[2],'center':state[0]},
                       a.output/f'{method}-{seed}.pt')
            print('STRONG HYBRID',seed,method,scores,flush=True)
        row['paired']={m:paired(values['split'],values[m]) for m in METHODS if m!='split'}
        result['seeds'].append(row)
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    result['split_differences']={}
    for method in METHODS:
        if method=='split':continue
        delta=np.array([s['rows']['split']['mixed_map']-s['rows'][method]['mixed_map']
                        for s in result['seeds']])
        rng=np.random.default_rng(20261127)
        boot=delta[rng.integers(10,size=(10000,10))].mean(1)
        result['split_differences'][method]={'mean':float(delta.mean()),
            'sd':float(delta.std(ddof=1)),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'positive':int((delta>0).sum())}
    result['complete']=True
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','run','archive','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
