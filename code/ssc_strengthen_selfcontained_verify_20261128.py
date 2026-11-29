"""Remote-only replay of 25 checkpoints starting from raw cached feature arrays."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ssc_review_prospective_20261127 import Joint
from ssc_review_controls_20261127 import Projection
from ssc_review_paired_geometry_20261127 import encode,search as hamming_search
from ssc_review_allocation_controls_20261127 import encode as hybrid_encode
from ssc_review_locked_full_opq_20261127 import representation
from ssc_review_exact_search_20261127 import search as cosine_search


def main(root):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.15)
    d=torch.device('cuda:0');runs=root/'runs';data=root/'data/icm/ssc'
    raw=torch.as_tensor(np.load(data/'F_train.npy'),device=d)
    test_raw=torch.as_tensor(np.load(data/'F_val.npy'),device=d);vy=np.load(data/'y_val.npy')
    groups=[]
    for part in (0,1):groups.append((runs/f'ssc_strengthen_opq_archive_20261128/part{part}',False))
    for part in (0,1,2):groups.append((runs/f'ssc_strengthen_locked_imagenet_20261128/part{part}',True))
    output={'complete':False,'rows':[],'starts_from_raw_cached_features':True,'all_normalization_restored_from_checkpoint':True,'ap_absolute_tolerance':2e-7}
    for folder,locked in groups:
        record=json.loads((folder/'result.json').read_text());assert record['complete']
        for row in record['rows']:
            seed=record['seed'] if locked else row['seed'];method=row['method']
            stem=method if locked else f'opq-{seed}'
            meta=json.loads((folder/'partition.json' if locked else runs/f'ssc_review_20261127/causal_pairs/ImageNet100-seed-{seed}/partition.json').read_text())
            sq=np.array(meta['source_queries']);pq=np.array(meta['later_queries']);gallery=np.array(meta['gallery'])
            ck=torch.load(folder/(stem+'.pt'),map_location=d,weights_only=True)
            assert all(torch.isfinite(ck[key]).all() for key in ('mean','std','center')) and (ck['std']>0).all()
            x=(raw-ck['mean'])/ck['std']-ck['center'];v=(test_raw-ck['mean'])/ck['std']-ck['center']
            if method=='opq':tc,tw=representation(x,ck);vc,vw=representation(v,ck)
            elif method=='itq':tc,tw=encode(x,ck['basis']);vc,vw=encode(v,ck['basis'])
            else:
                model=Projection(768,32).to(d) if method=='llc_mix' else Joint(ck['basis'],32).to(d)
                model.load_state_dict(ck['model']);model.eval()
                encoder=hybrid_encode if method=='llc_mix' else encode
                tc,tw=encoder(x,ck['basis'],model);vc,vw=encoder(v,ck['basis'],model)
                del model
            with np.load(folder/(stem+'.npz'),allow_pickle=False) as stored:
                assert np.array_equal(tw,stored['train_wire']) and np.array_equal(vw,stored['test_wire'])
                head=ck['source_head'];linear=nn.Linear(vc.shape[1],80).to(d);linear.load_state_dict(head['model']);linear.eval()
                with torch.no_grad():prediction=linear((vc[sq]-head['mean'])/head['std']).argmax(1).cpu().numpy()
                assert np.array_equal(prediction,stored['source_prediction'])
                for ids,key in ((sq,'source_ap'),(pq,'later_ap')):
                    if method=='opq':ap,_=cosine_search(vc[ids],vy[ids],vc[gallery],vy[gallery],False,ids,gallery)
                    else:ap,_=hamming_search(vc[ids],vy[ids],vc[gallery],vy[gallery],0 if method=='itq' else 32,4,2718,ids,gallery)
                    np.testing.assert_allclose(ap,stored[key],atol=2e-7,rtol=0)
                search_head=ck['receiver'];network=nn.Sequential(nn.Linear(vc.shape[1],256),nn.GELU(),nn.Linear(256,64)).to(d)
                network.load_state_dict(search_head['model']);network.eval()
                with torch.no_grad():embedding=network((vc-search_head['mean'])/search_head['std'])
                ap,_=cosine_search(embedding[pq],vy[pq],embedding[gallery],vy[gallery],False,pq,gallery)
                np.testing.assert_allclose(ap,stored['neural_ap'],atol=2e-7,rtol=0)
            output['rows'].append({'seed':seed,'method':method,'locked':locked,'raw_feature_checkpoint_replay':True,'exact_bytes_and_predictions':True,'direct_and_neural_ap_within_tolerance':True})
            print('SELFCONTAINED VERIFIED',seed,method,locked,flush=True)
            del x,v,tc,vc,ck,head,linear,network,embedding,search_head;torch.cuda.empty_cache()
    assert len(output['rows'])==25;output['complete']=True
    (runs/'ssc_strengthen_locked_imagenet_20261128/selfcontained_verification.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
