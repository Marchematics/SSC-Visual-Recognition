"""Remote-only independent wire/head/weighted-search reconciliation of ten same-allocation LLC hybrids."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ssc_residual_transfer import digest
from ssc_review_controls_20261127 import Projection
from ssc_review_allocation_controls_20261127 import encode
from ssc_review_paired_geometry_20261127 import search,select_weight,TIES
from ssc_review_causal_export_20261127 import xor_check
from ssc_review_exact_search_20261127 import search as cosine_search


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');base=a.run/'allocation32';r=json.loads((base/'result.json').read_text())
    assert r['complete'] and len(r['rows'])==10
    assert r['runner_sha256']==digest(Path(__file__).with_name('ssc_review_allocation_controls_20261127.py'))
    for path,sha in r['input_sha256'].items():assert digest(Path(path))==sha
    x,y,v,vy=[np.load(path,allow_pickle=False) for path in r['input_sha256']]
    x,v=torch.as_tensor(x,device=d),torch.as_tensor(v,device=d);checks=[]
    for row in r['rows']:
        seed=row['seed'];part=a.run/f'causal_pairs/ImageNet100-seed-{seed}/partition.json'
        assert digest(part)==row['partition_sha256'];meta=json.loads(part.read_text());gallery=np.array(meta['gallery'])
        ckpath=base/f'seed-{seed}.pt';artifact=base/f'seed-{seed}.npz'
        assert digest(ckpath)==row['checkpoint_sha256'] and digest(artifact)==row['npz_sha256']
        ck=torch.load(ckpath,map_location=d,weights_only=True)
        original=torch.load(part.parent/'itq-128-32.pt',map_location=d,weights_only=True)
        for key in ('basis','mean','std','center'):torch.testing.assert_close(ck[key],original[key],rtol=0,atol=0)
        model=Projection(768,32).to(d);model.load_state_dict(ck['model']);model.eval()
        train,tw=encode((x-ck['mean'])/ck['std']-ck['center'],ck['basis'],model)
        code,vw=encode((v-ck['mean'])/ck['std']-ck['center'],ck['basis'],model)
        with np.load(artifact,allow_pickle=False) as z:
            np.testing.assert_array_equal(tw,z['train_wire']);np.testing.assert_array_equal(vw,z['test_wire'])
            for group in ('source','later'):
                queries=np.array(meta[group+'_queries']);fit=np.array(meta[group+'_fit']);classes=np.array(meta[group+'_classes'])
                head=ck['linear_heads'][group];clf=nn.Linear(128,head['classes']).to(d);clf.load_state_dict(head['model']);clf.eval()
                torch.testing.assert_close(head['mean'],train[fit].mean(0),rtol=0,atol=0)
                torch.testing.assert_close(head['std'],train[fit].std(0,unbiased=False).clamp_min(1e-6),rtol=0,atol=0)
                with torch.no_grad():pred=clf((code[queries]-head['mean'])/head['std']).argmax(1).cpu().numpy()
                np.testing.assert_array_equal(pred,z[group+'_prediction']);np.testing.assert_array_equal(z[group+'_labels'],np.searchsorted(classes,vy[queries]))
                assert abs(float((pred==z[group+'_labels']).mean())-row[group+'_linear'])<1e-12
                assert abs(float(z[group+'_ap_ties'][0].mean())-row[group+'_mixed_map'])<1e-12
                for i,tie in enumerate(TIES):
                    ap,_=search(code[queries],vy[queries],code[gallery],vy[gallery],32,4,tie,queries,gallery)
                    np.testing.assert_allclose(ap,z[group+'_ap_ties'][i],rtol=0,atol=2e-7)
                    xor_check(vw,vy,queries,gallery,32,4,tie,ap)
                ap,_=search(code[queries],vy[queries],code[gallery],vy[gallery],32,row['distance']['selected_units'],2718,queries,gallery)
                np.testing.assert_allclose(ap,z[group+'_weighted_ap'],rtol=0,atol=2e-7)
                xor_check(vw,vy,queries,gallery,32,row['distance']['selected_units'],2718,ap)
                assert abs(float(ap.mean())-row[group+'_weighted_map'])<1e-12
            queries=np.array(meta['later_queries'])
            for kind,head in ck['search_heads'].items():
                model=(nn.Linear(128,64) if kind=='linear' else nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,64))).to(d)
                model.load_state_dict(head['model']);model.eval()
                with torch.no_grad():emb=torch.cat([model((part-head['mean'])/head['std']) for part in code.split(8192)])
                ap,_=cosine_search(emb[queries],vy[queries],emb[gallery],vy[gallery],False,queries,gallery)
                np.testing.assert_allclose(ap,z[kind+'_search_ap'],rtol=0,atol=2e-7)
                assert abs(float(ap.mean())-row[kind+'_search_map'])<1e-12
        distance=select_weight(train,y,{g:np.array(ids) for g,ids in meta['validation'].items()},np.array(meta['validation_gallery']),32)
        assert distance=={k:v for k,v in row['distance'].items() if k!='locked_unix'}
        assert json.loads((base/f'seed-{seed}_distance.json').read_text())==row['distance']
        checks.append({'seed':seed,'full_sender_wire_replay':True,'full_query_readout_replay':True,'independent_XOR_rankings':80})
        print('VERIFIED HYBRID SEARCH',seed,flush=True)
    r.update(verified_complete=True,checks=checks,independent_XOR_rankings=800,verifier_sha256=digest(Path(__file__)),input_result_sha256=digest(base/'result.json'))
    a.output.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
