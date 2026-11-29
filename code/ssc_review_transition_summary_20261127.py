"""Remote-only paired block margins and neighbor transitions from independently verified query records."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values):
    v=np.asarray(values,dtype='f8');rng=np.random.default_rng(20261127)
    means=v[rng.integers(len(v),size=(10000,len(v)))].mean(1)
    return {'mean':float(v.mean()),'sd':float(v.std(ddof=1)),'ci95':np.quantile(means,[.025,.975]).tolist(),
            'positive':int((v>0).sum()),'all':v.tolist()}


def run(a):
    source=a.run/'reuse_summary.json';r=json.loads(source.read_text());assert r['verified_complete']
    valpath=next(Path(p) for p in r['label_hashes'] if Path(p).name=='y_val.npy')
    assert digest(valpath)==r['label_hashes'][str(valpath)];y=np.load(valpath,allow_pickle=False);rows=[]
    for seed in range(10):
        meta=json.loads((a.run/f'causal_pairs/ImageNet100-seed-{seed}/partition.json').read_text());queries=np.array(meta['later_queries'])
        for method in ('joint','masked'):
            path=a.run/f'reuse_diagnostics/{seed}-{method}-blocks.npz'
            expected=next(v['artifact_sha256'] for v in r['block_rows'] if v['seed']==seed and v['method']==method)
            assert digest(path)==expected
            with np.load(path,allow_pickle=False) as z:
                sketch=z['sketch_later_neighbor'];full=z['full_later_neighbor']
                sc=y[sketch]==y[queries];fc=y[full]==y[queries];old=np.isin(y[sketch],meta['source_classes'])
                values={g:float((z['full_'+g+'_ap']-z['sketch_'+g+'_ap']).astype('f8').mean()) for g in ('source','later')}
                rows.append({'seed':seed,'method':method,'source_full_minus_sketch_mAP':values['source'],
                     'later_full_minus_sketch_mAP':values['later'],'later_queries':len(queries),
                     'sketch_wrong_to_full_correct':float((~sc&fc).mean()),'sketch_correct_to_full_wrong':float((sc&~fc).mean()),
                     'source_distractor_to_correct':float((old&fc).mean()),'AP_improved_query_fraction':float((z['full_later_ap']>z['sketch_later_ap']).mean()),
                     'input_artifact_sha256':expected})
    metrics=('source_full_minus_sketch_mAP','later_full_minus_sketch_mAP','sketch_wrong_to_full_correct','sketch_correct_to_full_wrong','source_distractor_to_correct','AP_improved_query_fraction')
    summary={method:{k:interval([v[k] for v in rows if v['method']==method]) for k in metrics} for method in ('joint','masked')}
    a.output.write_text(json.dumps({'complete':True,'verified_input':True,'rows':rows,'summary':summary,
        'input_summary_sha256':digest(source),'runner_sha256':digest(Path(__file__)),
        'scope':'tenfixed-data class/seedpairs;pointwisecase-bootstrap,10000draws;allqueryarraysalreadyindependentlyreplayed'},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','output'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
