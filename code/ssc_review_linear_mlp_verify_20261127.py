"""Remote-only independent no-cosine-head control reconciliation and paired scalar intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ssc_residual_transfer import digest
from ssc_review_prospective_20261127 import Joint
from ssc_review_paired_geometry_20261127 import encode,search
from ssc_review_causal_export_20261127 import xor_check,paired_split


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');base=a.run/'two_head_control';r=json.loads((base/'result.json').read_text())
    assert r['complete'] and len(r['rows'])==20
    assert r['runner_sha256']==digest(Path(__file__).with_name('ssc_review_linear_mlp_control_20261127.py'))
    for path,sha in r['input_sha256'].items():assert digest(Path(path))==sha
    x,y,v,vy=[np.load(path,allow_pickle=False) for path in r['input_sha256']]
    x,v=torch.as_tensor(x,device=d),torch.as_tensor(v,device=d);checks=[]
    for row in r['rows']:
        prefix=base/f'{row["seed"]}-{row["method"]}';artifact=Path(str(prefix)+'.npz');ckpath=Path(str(prefix)+'.pt')
        assert digest(artifact)==row['npz_sha256'] and digest(ckpath)==row['checkpoint_sha256']
        meta=json.loads((a.run/f'causal_pairs/ImageNet100-seed-{row["seed"]}/partition.json').read_text());ck=torch.load(ckpath,map_location=d,weights_only=True)
        model=Joint(ck['basis'],32).to(d);model.load_state_dict(ck['model']);model.eval()
        tr,tw=encode((x-ck['mean'])/ck['std']-ck['center'],ck['basis'],model)
        code,vw=encode((v-ck['mean'])/ck['std']-ck['center'],ck['basis'],model)
        with np.load(artifact,allow_pickle=False) as z:
            np.testing.assert_array_equal(tw,z['train_wire']);np.testing.assert_array_equal(vw,z['test_wire'])
            for group in ('source','later'):
                query=np.array(meta[group+'_queries']);fit=np.array(meta[group+'_fit']);head=ck['heads'][group]
                clf=nn.Linear(128,head['classes']).to(d);clf.load_state_dict(head['model']);clf.eval()
                torch.testing.assert_close(head['mean'],tr[fit].mean(0),rtol=0,atol=0)
                torch.testing.assert_close(head['std'],tr[fit].std(0,unbiased=False).clamp_min(1e-6),rtol=0,atol=0)
                with torch.no_grad():pred=clf((code[query]-head['mean'])/head['std']).argmax(1).cpu().numpy()
                np.testing.assert_array_equal(pred,z[group+'_prediction']);np.testing.assert_array_equal(z[group+'_labels'],np.searchsorted(meta[group+'_classes'],vy[query]))
                ap,_=search(code[query],vy[query],code,vy,32,4,2718,query,np.arange(len(vy)))
                np.testing.assert_allclose(ap,z[group+'_ap'],rtol=0,atol=2e-7)
                assert abs(float(ap.mean())-row[group+'_mixed_map'])<1e-12
                assert abs(float((pred==z[group+'_labels']).mean())-row[group+'_linear'])<1e-12
                xor_check(vw,vy,query,np.arange(len(vy)),32,4,2718,ap)
        checks.append({'seed':row['seed'],'method':row['method'],'full_wire_and_readouts':True,'independent_XOR_rankings':20})
        print('VERIFIED TWO HEAD',row['seed'],row['method'],flush=True)
    pairs=[]
    for seed in range(10):
        j=next(v for v in r['rows'] if v['seed']==seed and v['method']=='joint');m=next(v for v in r['rows'] if v['seed']==seed and v['method']=='masked')
        assert j['training']==m['training'];pairs.append((j,m))
    metrics=('source_linear','later_linear','source_mixed_map','later_mixed_map')
    r.update(verified_complete=True,checks=checks,independent_XOR_rankings=400,
             paired_joint_minus_masked={k:paired_split([j[k]-m[k] for j,m in pairs]) for k in metrics},
             verifier_sha256=digest(Path(__file__)),input_result_sha256=digest(base/'result.json'))
    a.output.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
