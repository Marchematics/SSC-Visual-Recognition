"""Remote-only locked 96+32/Mixup confirmation on new ImageNet assignments."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import ssc_strengthen_initialization_20261128 as selected
from ssc_strengthen_aug_controls_20261128 import fit as fit_control
from ssc_review_prospective_20261127 import basis_for, Joint
from ssc_review_controls_20261127 import Projection
from ssc_review_paired_geometry_20261127 import encode, search, linear_readout, fit_search
from ssc_review_allocation_controls_20261127 import encode as hybrid_encode
from ssc_review_exact_search_20261127 import search as cosine_search
from ssc_review_locked_full_opq_20261127 import fit_opq, representation

PLAN = dict(class_seeds=[491101,491102,491103], fitting_seeds=[71,72,73],
            bits=128, sketch=96, learned=32, width=1024, source_epochs=60,
            llc_epochs=120, feature_mixup_alpha=.1, receiver_steps=1000,
            search_epochs=60, reserved_training_rows_per_class=100,
            methods=['itq','joint','masked','llc_mix','opq'],
            opq='Full768, sixteen8bitindices, fourrotationstages, tenLloydsteps/stage',
            selection='All settings fixed before new assignments are scored; no tuning in this run')


def save(path, value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.15)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/'plan.json',dict(PLAN,locked_at=time.time(),case=a.case))
    d=torch.device('cuda:0');selected.MODE=1
    raw=torch.as_tensor(np.load(a.data/'F_train.npy'),device=d)
    test_raw=torch.as_tensor(np.load(a.data/'F_val.npy'),device=d)
    y=np.load(a.data/'y_train.npy');vy=np.load(a.data/'y_val.npy')
    class_seed=PLAN['class_seeds'][a.case];seed=PLAN['fitting_seeds'][a.case]
    order=np.random.default_rng(class_seed).permutation(100)
    source,later=np.sort(order[:80]),np.sort(order[80:])
    rng=np.random.default_rng(class_seed+20261128)
    cal=np.concatenate([rng.permutation(np.flatnonzero(y==c))[:100] for c in range(100)])
    fit=np.setdiff1d(np.arange(len(y)),cal);sf=fit[np.isin(y[fit],source)];pf=fit[np.isin(y[fit],later)]
    sq=np.flatnonzero(np.isin(vy,source));pq=np.flatnonzero(np.isin(vy,later));gallery=np.arange(len(vy))
    mean=raw[sf].mean(0);std=raw[sf].std(0,unbiased=False).clamp_min(1e-6)
    x=(raw-mean)/std;center=x[sf].mean(0);x-=center;test=(test_raw-mean)/std-center
    del raw,test_raw
    sy=torch.as_tensor(np.searchsorted(source,y[sf]),device=d);py=torch.as_tensor(np.searchsorted(later,y[pf]),device=d)
    basis=basis_for(x[sf],128,seed)
    save(a.output/'partition.json',{'source_classes':source.tolist(),'later_classes':later.tolist(),
        'source_fit':sf.tolist(),'later_fit':pf.tolist(),'source_queries':sq.tolist(),
        'later_queries':pq.tolist(),'gallery':gallery.tolist()})
    result={'complete':False,'case':a.case,'class_seed':class_seed,'seed':seed,'plan':PLAN,'rows':[]}
    profiles=[]
    for method in PLAN['methods']:
        print('LOCKED START',a.case,method,flush=True)
        profile=None;state={'basis':basis,'method':method}
        if method=='itq':
            model=None
        elif method in ('joint','masked'):
            model,profile=selected.train(x[sf],sy,basis,32,80,seed,method=='masked');profiles.append(profile)
            state['model']=model.state_dict()
        elif method=='llc_mix':
            model=fit_control(x[sf],sy,basis,seed,method);state['model']=model.state_dict()
        else:
            model=None;state['basis']=torch.eye(768,device=d)
            state['rotation'],state['books']=fit_opq(x[sf],state['basis'])
        def encode_state(inputs, checkpoint):
            name=checkpoint['method']
            if name=='opq':return representation(inputs,checkpoint)
            if name=='itq':return encode(inputs,checkpoint['basis'])
            net=Projection(768,32).to(d) if name=='llc_mix' else Joint(checkpoint['basis'],32).to(d)
            net.load_state_dict(checkpoint['model']);net.eval()
            return hybrid_encode(inputs,checkpoint['basis'],net) if name=='llc_mix' else encode(inputs,checkpoint['basis'],net)
        tc,tw=encode_state(x,state);vc,vw=encode_state(test,state)
        assert tw.dtype==vw.dtype==np.uint8 and tw.shape[1]==vw.shape[1]==16
        pred,head=linear_readout(tc[sf],sy,vc[sq],80,seed)
        def direct(code,ids):
            if method=='opq':return cosine_search(code[ids],vy[ids],code[gallery],vy[gallery],False,ids,gallery)[0]
            return search(code[ids],vy[ids],code[gallery],vy[gallery],0 if method=='itq' else 32,4,2718,ids,gallery)[0]
        sap=direct(vc,sq);tap=direct(vc,pq)
        emb,receiver=fit_search(tc[pf],py,vc,20,seed,'mlp')
        nap,_=cosine_search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery)
        row={'method':method,'source_linear':float((pred==np.searchsorted(source,vy[sq])).mean()),
             'source_mixed_map':float(sap.mean()),'later_mixed_map':float(tap.mean()),'MLP_search_map':float(nap.mean()),'training':profile}
        assert all(np.isfinite(row[k]) and 0<=row[k]<=1 for k in ('source_linear','source_mixed_map','later_mixed_map','MLP_search_map'))
        state.update(mean=mean,std=std,center=center,source_head=head,receiver=receiver)
        torch.save(state,a.output/f'{method}.pt')
        np.savez_compressed(a.output/f'{method}.npz',train_wire=tw,test_wire=vw,source_prediction=pred,source_ap=sap,later_ap=tap,neural_ap=nap)
        # Reload the checkpoint, regenerate every wire, then replay all reported readers.
        del tc,vc,emb,model;torch.cuda.empty_cache()
        restored=torch.load(a.output/f'{method}.pt',map_location=d,weights_only=True)
        tc,rtw=encode_state(x,restored);vc,rvw=encode_state(test,restored)
        assert np.array_equal(tw,rtw) and np.array_equal(vw,rvw)
        replay=nn.Linear(vc.shape[1],80).to(d);replay.load_state_dict(restored['source_head']['model']);replay.eval()
        with torch.no_grad():rp=replay((vc[sq]-head['mean'])/head['std']).argmax(1).cpu().numpy()
        assert np.array_equal(pred,rp)
        for ids,expected in ((sq,sap),(pq,tap)):np.testing.assert_allclose(direct(vc,ids),expected,atol=2e-7,rtol=0)
        replay_search=nn.Sequential(nn.Linear(vc.shape[1],256),nn.GELU(),nn.Linear(256,64)).to(d)
        replay_search.load_state_dict(restored['receiver']['model']);replay_search.eval()
        with torch.no_grad():emb=replay_search((vc-receiver['mean'])/receiver['std'])
        rap,_=cosine_search(emb[pq],vy[pq],emb[gallery],vy[gallery],False,pq,gallery)
        np.testing.assert_allclose(rap,nap,atol=2e-7,rtol=0)
        row['checkpoint_wire_and_scores_replayed']=True;result['rows'].append(row);save(a.output/'result.json',result)
        print('LOCKED RESULT',a.case,row,flush=True)
        del state,restored,tc,vc,emb,replay,replay_search;torch.cuda.empty_cache()
    for key in ('initial_model_and_heads_sha256','all_epoch_row_orders_sha256'):assert profiles[0][key]==profiles[1][key]
    result['complete']=len(result['rows'])==5;save(a.output/'result.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--case',type=int,choices=(0,1,2),required=True)
    main(p.parse_args())
