"""Remote-only reconciliation of expanded fitted search and frozen-block diagnostics."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ssc_residual_transfer import digest
from ssc_review_reuse_diagnostics_20261127 import head_model
from ssc_review_paired_geometry_20261127 import search
from ssc_review_exact_search_20261127 import search as cosine_search,pack
from ssc_review_causal_export_20261127 import xor_check,paired_split


def run(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.20)
    d=torch.device('cuda:0');base=a.run/'reuse_diagnostics';r=json.loads((base/'result.json').read_text())
    assert r['complete'] and len(r['search_rows'])==40 and len(r['block_rows'])==120
    assert r['runner_sha256']==digest(Path(__file__).with_name('ssc_review_reuse_diagnostics_20261127.py'))
    assert r['causal_summary_sha256']==digest(a.run/'causal_summary.json')
    assert r['allocation_summary_sha256']==digest(a.run/'allocation32_summary.json')
    for path,sha in r['label_hashes'].items():assert digest(Path(path))==sha
    y,vy=[np.load(path,allow_pickle=False) for path in r['label_hashes']];checks=[];blockchecks=[]
    original=json.loads((a.run/'causal_summary.json').read_text());baseline=json.loads((a.run/'allocation32_summary.json').read_text())
    for row in r['search_rows']:
        if row['method']=='llc_split':
            expected=next(v for v in baseline['rows'] if v['seed']==row['seed'])
            for key,value in row.items():
                if key not in ('method',):assert expected[key]==value
            continue
        seed,method=row['seed'],row['method'];part=a.run/f'causal_pairs/ImageNet100-seed-{seed}/partition.json';meta=json.loads(part.read_text())
        source=a.run/row['source_artifact'];assert digest(source)==row['source_artifact_sha256']
        expected=next(v for v in original['rows'] if v['dataset']=='ImageNet-100' and v['seed']==seed and v['method']==method and (method=='itq' or v['allocation_learned']==32))
        assert expected['npz_sha256']==row['source_artifact_sha256']
        with np.load(source,allow_pickle=False) as z:
            train=torch.as_tensor(np.unpackbits(z['train_wire'],axis=1).astype('f4')*2-1,device=d)
            code=torch.as_tensor(np.unpackbits(z['test_wire'],axis=1).astype('f4')*2-1,device=d)
        query=np.array(meta['later_queries']);fit=np.array(meta['later_fit']);gallery=np.array(meta['gallery'])
        prefix=base/f'{seed}-{method}';ckpath=Path(str(prefix)+'.pt');artifact=Path(str(prefix)+'.npz')
        assert digest(ckpath)==row['checkpoint_sha256'] and digest(artifact)==row['npz_sha256']
        ck=torch.load(ckpath,map_location=d,weights_only=True)
        with np.load(artifact,allow_pickle=False) as z:
            for kind,head in ck.items():
                torch.testing.assert_close(head['mean'],train[fit].mean(0),rtol=0,atol=0)
                torch.testing.assert_close(head['std'],train[fit].std(0,unbiased=False).clamp_min(1e-6),rtol=0,atol=0)
                model=head_model(head,d)
                with torch.no_grad():emb=torch.cat([model((p-head['mean'])/head['std']) for p in code.split(8192)])
                ap,_=cosine_search(emb[query],vy[query],emb[gallery],vy[gallery],False,query,gallery)
                np.testing.assert_allclose(ap,z[kind+'_search_ap'],rtol=0,atol=2e-7)
                assert abs(float(ap.mean())-row[kind+'_search_map'])<1e-12
        checks.append({'seed':seed,'method':method,'full_search_replay':True})
        if method!='itq':
            path=base/f'{seed}-{method}-blocks.npz'
            with np.load(path,allow_pickle=False) as z:
                for view,sl in [('sketch',slice(0,96)),('learned',slice(96,128)),('full',slice(0,128))]:
                    selected=code[:,sl];wire=pack(selected)
                    for group in ('source','later'):
                        rowb=next(v for v in r['block_rows'] if all(v[k]==val for k,val in [('seed',seed),('method',method),('view',view),('group',group)]))
                        assert digest(path)==rowb['artifact_sha256'];qids=np.array(meta[group+'_queries'])
                        ap,_=search(selected[qids],vy[qids],selected[gallery],vy[gallery],0,4,2718,qids,gallery)
                        np.testing.assert_allclose(ap,z[view+'_'+group+'_ap'],rtol=0,atol=2e-7)
                        assert abs(float(ap.mean())-rowb['mixed_map'])<1e-12
                        xor_check(wire,vy,qids,gallery,0,4,2718,ap)
                        near=z[view+'_'+group+'_neighbor'];correct=vy[near]==vy[qids];source_group=np.isin(vy[near],meta['source_classes'])
                        values={'correct_neighbor':float(correct.mean()),'wrong_source_neighbor':float((source_group&~correct).mean()),'wrong_later_neighbor':float((~source_group&~correct).mean())}
                        for key,value in values.items():assert abs(value-rowb[key])<1e-12
                        assert abs(sum(values.values())-1)<1e-12
                        perm=np.random.default_rng(2718).permutation(len(gallery));gp=gallery[perm]
                        lut=np.unpackbits(np.arange(256,dtype='uint8')[:,None],axis=1).sum(1)
                        for pos in np.linspace(0,len(qids)-1,10,dtype=int):
                            distance=lut[np.bitwise_xor(wire[qids[pos]],wire[gp])].sum(1);distance[gp==qids[pos]]=wire.shape[1]*8+1
                            assert int(gp[np.argsort(distance,kind='stable')[0]])==int(near[pos])
                        blockchecks.append({'seed':seed,'method':method,'view':view,'group':group,'full_AP_replay':True,'XOR_AP_and_first_neighbor_checks':10})
        print('VERIFIED EXTENDED REUSE',seed,method,flush=True)
    contrasts={};metrics=('source_linear','later_linear','source_mixed_map','later_mixed_map','linear_search_map','MLP_search_map')
    for reference in ('itq','masked','llc_split'):
        pairs=[]
        for seed in range(10):
            j=next(v for v in r['search_rows'] if v['seed']==seed and v['method']=='joint')
            m=next(v for v in r['search_rows'] if v['seed']==seed and v['method']==reference);pairs.append((j,m))
        contrasts[reference]={k:paired_split([j[k]-m[k] for j,m in pairs]) for k in metrics}
    r.update(verified_complete=True,search_checks=checks,block_checks=blockchecks,independent_XOR_rankings=1200,
             paired_joint_minus=contrasts,verifier_sha256=digest(Path(__file__)),input_result_sha256=digest(base/'result.json'))
    a.output.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
