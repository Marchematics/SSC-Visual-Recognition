"""Remote-only independent replay of all completed locked confirmation partitions."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ssc_residual_transfer import digest
from ssc_review_locked_confirmation_20261127 import representation,PLAN
from ssc_review_paired_geometry_20261127 import search
from ssc_review_exact_search_20261127 import search as cosine_search


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');base=a.run/'locked_confirmation';r=json.loads((base/'result.json').read_text())
    assert r['plan']==PLAN and r['plan_sha256']==digest(base/'plan.json')
    assert r['runner_sha256']==digest(Path(__file__).with_name('ssc_review_locked_confirmation_20261127.py'))
    completed=[split for split in range(3) if {v['method'] for v in r['rows'] if v['split']==split}==set(PLAN['methods'])]
    assert completed
    for path,sha in r['inputs'].items():assert digest(Path(path))==sha
    raw,y,val,vy=[np.load(path,allow_pickle=False) for path in r['inputs']];raw,val=torch.as_tensor(raw,device=d),torch.as_tensor(val,device=d)
    rows=[v for v in r['rows'] if v['split'] in completed];checks=[]
    for row in rows:
        split,method=row['split'],row['method'];prefix=base/f'{split}-{method}';cp=Path(str(prefix)+'.pt');apath=Path(str(prefix)+'.npz')
        assert digest(cp)==row['checkpoint_sha256'] and digest(apath)==row['npz_sha256']
        meta=json.loads((base/f'partition-{split}.json').read_text());ck=torch.load(cp,map_location=d,weights_only=True)
        sf=np.array(meta['source_fit']);torch.testing.assert_close(ck['mean'],raw[sf].mean(0),rtol=0,atol=0)
        torch.testing.assert_close(ck['std'],raw[sf].std(0,unbiased=False).clamp_min(1e-6),rtol=0,atol=0)
        x=(raw-ck['mean'])/ck['std'];v=(val-ck['mean'])/ck['std'];torch.testing.assert_close(ck['center'],x[sf].mean(0),rtol=0,atol=0);x-=ck['center'];v-=ck['center']
        tr,tw=representation(x,ck);code,vw=representation(v,ck);width=code.shape[1];gallery=np.array(meta['gallery'])
        with np.load(apath,allow_pickle=False) as z:
            if method!='float':np.testing.assert_array_equal(tw,z['train_wire']);np.testing.assert_array_equal(vw,z['test_wire']);assert tw.shape[1]==16
            for group in ('source','later','few'):
                ids=np.array(meta['source_fit' if group=='source' else ('later_fit' if group=='later' else 'few_fit')]);q=np.array(meta['source_queries' if group=='source' else 'later_queries']);classes=meta['source_classes' if group=='source' else 'later_classes']
                head=ck['heads'][group];model=nn.Linear(width,head['classes']).to(d);model.load_state_dict(head['model']);model.eval()
                torch.testing.assert_close(head['mean'],tr[ids].mean(0),rtol=0,atol=0);torch.testing.assert_close(head['std'],tr[ids].std(0,unbiased=False).clamp_min(1e-6),rtol=0,atol=0)
                with torch.no_grad():pred=model((code[q]-head['mean'])/head['std']).argmax(1).cpu().numpy()
                np.testing.assert_array_equal(pred,z[group+'_prediction']);np.testing.assert_array_equal(z[group+'_labels'],np.searchsorted(classes,vy[q]))
                assert abs(float((pred==z[group+'_labels']).mean())-row[group+'_accuracy'])<1e-12
            for group in ('source','later'):
                q=np.array(meta[group+'_queries'])
                ap,_=(cosine_search(code[q],vy[q],code[gallery],vy[gallery],False,q,gallery) if method in ('float','opq') else search(code[q],vy[q],code[gallery],vy[gallery],0,4,2718,q,gallery))
                np.testing.assert_allclose(ap,z[group+'_ap'],rtol=0,atol=2e-7);assert abs(float(ap.mean())-row[group+'_mAP'])<1e-12
            q=np.array(meta['later_queries'])
            for group,head in ck['search_heads'].items():
                model=nn.Sequential(nn.Linear(width,256),nn.GELU(),nn.Linear(256,64)).to(d);model.load_state_dict(head['model']);model.eval()
                with torch.no_grad():emb=torch.cat([model((p-head['mean'])/head['std']) for p in code.split(8192)])
                ap,_=cosine_search(emb[q],vy[q],emb[gallery],vy[gallery],False,q,gallery)
                np.testing.assert_allclose(ap,z[group+'_neural_ap'],rtol=0,atol=2e-7);assert abs(float(ap.mean())-row[group+'_neural_mAP'])<1e-12
        checks.append({'split':split,'method':method,'full_wire_and_all_readout_replay':True});print('VERIFIED LOCKED',split,method,flush=True)
    services=[]
    for split in completed:
        case=[v for v in rows if v['split']==split];original=next(v for v in case if v['method']=='float')
        for row in case:
            admissible=row['source_accuracy']>=original['source_accuracy']-.02
            dominated=any(v['source_accuracy']>=row['source_accuracy'] and v['later_neural_mAP']>=row['later_neural_mAP'] and (v['source_accuracy']>row['source_accuracy'] or v['later_neural_mAP']>row['later_neural_mAP']) for v in case if v['method']!='float' and row['method']!='float')
            services.append({'split':split,'method':row['method'],'source_loss_pp':100*(original['source_accuracy']-row['source_accuracy']),'source_2pp_feasible':admissible,'pareto_at_128bits':None if row['method']=='float' else not dominated})
    r.update(verified_complete=True,rows=rows,completed_partitions=completed,checks=checks,services=services,
             source_run_complete=r['complete'],complete=True,verifier_sha256=digest(Path(__file__)),input_result_sha256=digest(base/'result.json'),end_verification_unix=time.time())
    a.output.write_text(json.dumps(r,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
