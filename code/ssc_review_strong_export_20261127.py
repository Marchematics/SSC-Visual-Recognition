"""Remote-only independent scalar exporter and XOR-Hamming reconciliation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def direct_check(wire,labels,query_ids,stored):
    perm=np.random.default_rng(2718).permutation(len(wire))
    lut=np.unpackbits(np.arange(256,dtype='uint8')[:,None],axis=1).sum(1)
    for pos in np.linspace(0,len(query_ids)-1,10,dtype=int):
        q=query_ids[pos]
        distance=lut[np.bitwise_xor(wire[q],wire[perm])].sum(1)
        distance[perm==q]=wire.shape[1]*8+1
        order=np.argsort(distance,kind='stable');ids=perm[order]
        rel=(labels[ids]==labels[q])&(ids!=q)
        ap=(rel*np.cumsum(rel)/np.arange(1,len(rel)+1)).sum()/rel.sum()
        np.testing.assert_allclose(ap,stored[pos],atol=2e-7,rtol=0)


def run(a):
    root=a.run/'strong_hybrids';r=json.loads((root/'result.json').read_text())
    assert r['complete'] and len(r['seeds'])==10
    labels=np.load(a.data/'y_val.npy',allow_pickle=False)
    checks=[]
    for row in r['seeds']:
        tv=np.isin(labels,row['target_classes']);sv=~tv
        wires={}
        for method,score in row['rows'].items():
            path=root/f'{method}-{row["seed"]}.npz'
            assert sha(path)==score['sha256']
            with np.load(path,allow_pickle=False) as z:
                for prefix,mask,classes in [('source',sv,row['source_classes']),('target',tv,row['target_classes'])]:
                    np.testing.assert_array_equal(z[prefix+'_labels'],np.searchsorted(classes,labels[mask]))
                    value=float((z[prefix+'_prediction']==z[prefix+'_labels']).mean())
                    assert abs(value-score[prefix+'_linear'])<1e-12
                for key,metric in [('mixed_ap','mixed_map'),('target_only_ap','target_only_map')]:
                    assert abs(float(z[key].mean())-score[metric])<1e-12
                wire=z['eval_wire'];assert wire.shape==(5000,16) and wire.dtype==np.uint8
                direct_check(wire,labels,np.flatnonzero(tv),z['mixed_ap'])
                direct_check(wire[tv],labels[tv],np.arange(tv.sum()),z['target_only_ap'])
                wires[method]=wire.copy()
            checks.append({'seed':row['seed'],'method':method,'artifact_sha256':score['sha256'],
                           'independent_XOR_queries':20})
        for method,n in [('split',8),('independent',8),('llc_split',8),('split16',14),('split32',12)]:
            np.testing.assert_array_equal(wires[method][:,:n],wires['itq'][:,:n])
    metrics=('source_linear','target_linear','mixed_map','target_only_map')
    aggregate={}
    paired={}
    for method in r['methods']:
        aggregate[method]={key:{'mean':float(np.mean([s['rows'][method][key] for s in r['seeds']])),
                                'sd':float(np.std([s['rows'][method][key] for s in r['seeds']],ddof=1))}
                           for key in metrics}
        if method=='split':continue
        paired[method]={}
        for key in metrics:
            delta=np.array([s['rows']['split'][key]-s['rows'][method][key] for s in r['seeds']])
            rng=np.random.default_rng(20261127)
            ci=np.quantile(delta[rng.integers(10,size=(10000,10))].mean(1),[.025,.975])
            paired[method][key]={'mean':float(delta.mean()),'sd':float(delta.std(ddof=1)),
                                 'ci95':ci.tolist(),'positive':int((delta>0).sum()),'all':delta.tolist()}
    output={'complete':True,'input_sha256':sha(root/'result.json'),'rows':r['seeds'],
            'methods':r['methods'],'aggregate':aggregate,'paired_joint_minus':paired,
            'checks':checks,'independent_XOR_queries':len(checks)*20,
            'search':r['search'],'exporter_sha256':sha(Path(__file__)),
            'uncertainty':'paired class-partition bootstrap,10000 draws; fixed dataset; no multiplicity adjustment'}
    a.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'aggregate':aggregate,'paired':paired,'checks':len(checks)},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','data','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
