"""Remote-only bind the 25 OPQ/locked-confirmation exports to saved query outcomes."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def main(root):
    runs=root/'runs';labels=np.load(root/'data/icm/ssc/y_val.npy')
    groups=[]
    for part in (0,1):
        directory=runs/f'ssc_strengthen_opq_archive_20261128/part{part}'
        groups.append((directory,directory/'result.json',False))
    for part in (0,1,2):
        directory=runs/f'ssc_strengthen_locked_imagenet_20261128/part{part}'
        groups.append((directory,directory/'result.json',True))
    result={'complete':False,'rows':[],'exports':[]}
    for directory,path,locked in groups:
        raw=path.read_bytes();record=json.loads(raw);assert record['complete']
        result['exports'].append({'path':str(path.relative_to(runs)),
          'sha256':hashlib.sha256(raw).hexdigest(),
          'canonical_sha256':hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()})
        for row in record['rows']:
            seed=record['seed'] if locked else row['seed']
            meta_path=directory/'partition.json' if locked else runs/f'ssc_review_20261127/causal_pairs/ImageNet100-seed-{seed}/partition.json'
            meta=json.loads(meta_path.read_text());expected=np.searchsorted(meta['source_classes'],labels[meta['source_queries']])
            artifact=directory/(row['method']+'.npz' if locked else f'opq-{seed}.npz')
            with np.load(artifact,allow_pickle=False) as saved:
                assert saved['train_wire'].dtype==saved['test_wire'].dtype==np.uint8
                assert saved['train_wire'].shape[1]==saved['test_wire'].shape[1]==16
                assert abs(float((saved['source_prediction']==expected).mean())-row['source_linear'])<2e-7
                for key,array in [('source_mixed_map','source_ap'),('later_mixed_map','later_ap'),('MLP_search_map','neural_ap')]:
                    assert np.isfinite(saved[array]).all() and abs(float(saved[array].mean())-row[key])<2e-7
            result['rows'].append({'seed':seed,'method':row['method'],'locked':locked,'scalars_match_saved_outcomes':True})
    assert len(result['rows'])==25
    result['complete']=True
    (runs/'ssc_strengthen_locked_imagenet_20261128/scalar_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('VERIFIED25newscalarrowsagainstpackedarchivesandqueryoutcomes')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
