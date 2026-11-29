"""Remote-only independent full-public replay reconciliation; no new sender fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ssc_residual_transfer import Encoder,digest,message,receiver
from ssc_review_exact_search_20261127 import pack,search


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');base=a.run/'public_primary_replay'
    r=json.loads((base/'result.json').read_text());assert r['complete']
    assert r['runner_sha256']==digest(Path(__file__).with_name('ssc_review_public_replay_20261127.py'))
    identity=json.loads((a.public/'identity.json').read_text())
    raw,val=[torch.as_tensor(np.load(a.public/f'F_{tag}.npy',allow_pickle=False),device=d) for tag in ('train','val')]
    y,vy=[np.load(a.public/f'y_{tag}.npy',allow_pickle=False) for tag in ('train','val')]
    source,later=np.array(r['source_classes']),np.array(r['later_classes'])
    sm,tm=np.isin(y,source),np.isin(y,later);sv,tv=np.isin(vy,source),np.isin(vy,later)
    sy=torch.as_tensor(np.searchsorted(source,y[sm]),device=d);ty=torch.as_tensor(np.searchsorted(later,y[tm]),device=d)
    checks=[]
    for method,row in r['rows'].items():
        ck=torch.load(base/f'{method}.pt',map_location=d,weights_only=True)
        mean=raw[sm].mean(0);std=raw[sm].std(0,unbiased=False).clamp_min(1e-6)
        torch.testing.assert_close(mean,ck['mean'],rtol=0,atol=0);torch.testing.assert_close(std,ck['std'],rtol=0,atol=0)
        x,v=(raw-mean)/std,(val-mean)/std
        state=ck['model'];model=Encoder(768,method,(state['center'],state['pca'],state['rotated'])).to(d)
        model.load_state_dict(state);model.eval()
        train=torch.empty((len(x),128),device=d);code=torch.empty((len(v),128),device=d)
        train[sm],_=message(model,x[sm]);train[tm],_=message(model,x[tm])
        code[sv],_=message(model,v[sv]);code[tv],_=message(model,v[tv])
        artifact=base/f'{method}.npz';assert digest(artifact)==row['npz_sha256']
        with np.load(artifact,allow_pickle=False) as z:
            np.testing.assert_array_equal(pack(train),z['train_wire']);np.testing.assert_array_equal(pack(code),z['test_wire'])
            pred=receiver(train[sm],sy,code[sv],80,0,1000,'linear')
            target=receiver(train[tm],ty,code[tv],20,0,1000,'linear')
            np.testing.assert_array_equal(pred,z['source_prediction']);np.testing.assert_array_equal(target,z['later_prediction'])
            ap,_=search(code[tv],vy[tv],code,vy,True,np.flatnonzero(tv),np.arange(len(vy)))
            np.testing.assert_allclose(ap,z['later_ap'],rtol=0,atol=2e-7)
            assert abs(float(ap.mean())-row['mixed_map'])<1e-12
            assert abs(float((pred==np.searchsorted(source,vy[sv])).mean())-row['source_linear'])<1e-12
        checks.append({'method':method,'full_wire_replay':True,'all_predictions_and_AP':True,
                       'checkpoint_sha256':digest(base/f'{method}.pt'),'npz_sha256':row['npz_sha256']})
        print('VERIFIED PUBLIC REPLAY',method,flush=True)
        del x,v,train,code,model
    r.update(verified_complete=True,checks=checks,public_input_identity=identity,
             verifier_sha256=digest(Path(__file__)),input_result_sha256=digest(base/'result.json'))
    a.output.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','public','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
