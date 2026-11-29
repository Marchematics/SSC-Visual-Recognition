"""Remote-only post-hoc paired intervals for every public-input operating point."""
import argparse
import json
from pathlib import Path
import numpy as np
from ssc_residual_transfer import digest

BITS=(128,256,512,1024)
BASELINES=('itq','llc_split','webp90')
NAMES=('linear','MLP','mAP','Recall1')


def run(a):
    r=json.loads((a.run/'prospective_summary.json').read_text());assert r['verified_complete']
    meta=json.loads((a.run/'prospective/partition.json').read_text())
    vy=np.load(a.data/'y_test.npy',allow_pickle=False)
    keys=[f'{bits}:{baseline}' for bits in BITS for baseline in BASELINES]
    groups=('source','proxy','final');deltas={};means=[];ses=[];strata={}
    for group in groups:
        candidate={};base={}
        for bits in BITS:
            candidate[bits]=np.mean([np.load(a.run/f'prospective/seed-{seed}/ssc-{bits}_test.npz',allow_pickle=False)[group]
                                     for seed in (0,1,2)],axis=0,dtype='f8')
            for baseline in BASELINES:
                name='webp90_test.npz' if baseline=='webp90' else f'{baseline}-{bits}_test.npz'
                base[bits,baseline]=np.mean([np.load(a.run/f'prospective/seed-{seed}'/name,allow_pickle=False)[group]
                                            for seed in (0,1,2)],axis=0,dtype='f8')
        delta=np.stack([candidate[bits]-base[bits,baseline] for bits in BITS for baseline in BASELINES])
        labels=vy[meta['groups'][group]['query_ids']]
        indices=[np.flatnonzero(labels==c) for c in np.unique(labels)]
        variance=sum((len(ids)/delta.shape[2])**2*delta[:,:,ids].var(2,ddof=1)/len(ids) for ids in indices)
        deltas[group]=delta;strata[group]=indices;means.append(delta.mean(2));ses.append(np.sqrt(variance))
    rng=np.random.default_rng(20261127);maxima=[]
    for _ in range(500):
        pieces=[]
        for i,group in enumerate(groups):
            ids=np.concatenate([rng.choice(rows,size=(20,len(rows)),replace=True) for rows in strata[group]],1)
            boot=deltas[group][:,:,ids].mean(3)
            denominator=np.where(ses[i]>1e-12,ses[i],1)
            pieces.append(np.abs((boot-means[i][:,:,None])/denominator[:,:,None]))
        maxima.extend(np.concatenate(pieces,axis=1).max(axis=(0,1)))
    critical=float(np.quantile(maxima,.95));rows=[]
    for j,key in enumerate(keys):
        bits,baseline=key.split(':')
        for i,group in enumerate(groups):
            for k,name in enumerate(NAMES):
                point=float(means[i][j,k]);width=float(critical*ses[i][j,k])
                rows.append({'bits':int(bits),'baseline':baseline,'family':group,'receiver':name,
                             'gain':point,'simultaneous_ci95':[point-width,point+width]})
    output={'complete':True,'rows':rows,'critical95':critical,'resamples':10000,
            'scope':'two-sided simultaneous family over4lengths x3baselines x3label-families x4receivers (144 endpoints)',
            'bootstrap':'stratified paired query resampling,shared indices,standardized maximum absolute error,fixed stratum SE',
            'interpretation':'post-hoc comparison;conditional on three fixed sender fits,readouts and fixed disjoint gallery;no changed selection or tolerance',
            'input_sha256':digest(a.run/'prospective_summary.json'),'runner_sha256':digest(Path(__file__))}
    a.output.write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('run','data','output'):p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
