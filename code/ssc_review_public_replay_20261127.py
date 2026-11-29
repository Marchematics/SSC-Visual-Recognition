"""Remote-only full-public-input extraction reconciliation and fresh primary-seed replay."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from ssc_residual_transfer import fit_itq,train_encoder,message,receiver,digest
from ssc_review_exact_search_20261127 import search,pack


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');a.output.mkdir(exist_ok=False)
    original=json.loads((a.run/'strong_hybrids/result.json').read_text())['seeds'][0]
    rows=np.array(original['source_classes']);later=np.array(original['target_classes'])
    result={'complete':False,'seed':0,'source_classes':rows.tolist(),'later_classes':later.tolist(),
            'runner_sha256':digest(Path(__file__)),'full_extraction':{},'rows':{},
            'preregistered_feature_tolerance':.001,'preregistered_score_tolerances':{'source_accuracy_pp':.5,'mixed_mAP_pp':1.0},
            'interpretation':'fresh fits from full pinned public extraction;record every difference;no retuning or byte-equality claim'}
    for tag in ('train','val'):
        f=np.load(a.public/f'F_{tag}.npy',mmap_mode='r',allow_pickle=False)
        old=np.load(a.data/f'F_{tag}.npy',mmap_mode='r',allow_pickle=False)
        y=np.load(a.public/f'y_{tag}.npy',allow_pickle=False)
        np.testing.assert_array_equal(y,np.load(a.data/f'y_{tag}.npy',allow_pickle=False))
        error=max(float(np.max(np.abs(f[i:i+4096]-old[i:i+4096]))) for i in range(0,len(f),4096))
        result['full_extraction'][tag]={'rows':len(f),'max_absolute_feature_error':error,
                                        'within_feature_tolerance':error<=.001,
                                        'rebuilt_feature_sha256':digest(a.public/f'F_{tag}.npy'),
                                        'measured_feature_sha256':digest(a.data/f'F_{tag}.npy'),
                                        'rebuilt_label_sha256':digest(a.public/f'y_{tag}.npy')}
    x,v=[torch.as_tensor(np.load(a.public/f'F_{tag}.npy',allow_pickle=False),device=d) for tag in ('train','val')]
    y,vy=[np.load(a.public/f'y_{tag}.npy',allow_pickle=False) for tag in ('train','val')]
    sm,tm=np.isin(y,rows),np.isin(y,later);sv,tv=np.isin(vy,rows),np.isin(vy,later)
    mean=x[sm].mean(0);std=x[sm].std(0,unbiased=False).clamp_min(1e-6)
    x,v=(x-mean)/std,(v-mean)/std
    sy=torch.as_tensor(np.searchsorted(rows,y[sm]),device=d);ty=torch.as_tensor(np.searchsorted(later,y[tm]),device=d)
    state=fit_itq(x[sm],0)
    for method in ('itq','supervised','split32','split'):
        model=train_encoder(x[sm],sy,method,state,0,60,nclass=80)
        train=torch.empty((len(x),128),device=d);code=torch.empty((len(v),128),device=d)
        train[sm],_=message(model,x[sm]);train[tm],_=message(model,x[tm])
        code[sv],_=message(model,v[sv]);code[tv],_=message(model,v[tv])
        pred=receiver(train[sm],sy,code[sv],80,0,1000,'linear')
        target=receiver(train[tm],ty,code[tv],20,0,1000,'linear')
        ap,_=search(code[tv],vy[tv],code,vy,True,np.flatnonzero(tv),np.arange(len(vy)))
        source_score=float((pred==np.searchsorted(rows,vy[sv])).mean());map_score=float(ap.mean())
        baseline=original['rows'][method]
        artifact=a.output/f'{method}.npz';np.savez_compressed(artifact,train_wire=pack(train),test_wire=pack(code),
              source_prediction=pred,source_labels=np.searchsorted(rows,vy[sv]),later_prediction=target,
              later_labels=np.searchsorted(later,vy[tv]),later_ap=ap)
        torch.save({'model':model.state_dict(),'mean':mean,'std':std,'method':method},a.output/f'{method}.pt')
        delta_source=source_score-baseline['source_linear'];delta_map=map_score-baseline['mixed_map']
        result['rows'][method]={'source_linear':source_score,'later_linear':float((target==np.searchsorted(later,vy[tv])).mean()),
                               'mixed_map':map_score,'measured_source_linear':baseline['source_linear'],
                               'measured_mixed_map':baseline['mixed_map'],'source_difference_pp':100*delta_source,
                               'mixed_map_difference_pp':100*delta_map,'within_score_tolerances':abs(delta_source)<=.005 and abs(delta_map)<=.01,
                               'npz_sha256':digest(artifact)}
        print('PUBLIC CLEAN REPLAY',method,result['rows'][method],flush=True)
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    result['complete']=True;result['end_unix']=time.time()
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','public','run','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
