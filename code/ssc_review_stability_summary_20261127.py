"""Remote-only reconciliation of all ten predeclared class partitions."""
import argparse
import json
from pathlib import Path

import numpy as np

from ssc_review_existing_summary_20261127 import digest, paired


def main(a):
    result = {'complete': False, 'splits': [], 'methods': {}, 'resamples': 10000,
              'interval_target': 'variation across randomized class partitions of this fixed dataset'}
    differences = []
    for seed in range(10):
        base = (a.archive / 'replay/fixed' / f'unseen-{seed}' if seed < 3 else
                a.run / 'stability' / f'seed-{seed}')
        record = json.loads((base / 'result.json').read_text())
        if not record['complete'] or record['seed'] != seed:
            raise ValueError('Incomplete stability split')
        if set(record['train_class_ids']) & set(record['test_class_ids']):
            raise ValueError('Source/target class overlap')
        row = {'seed': seed, 'target_class_ids': record['test_class_ids'], 'rows': {}}
        ap = {}
        for method in ('clean', 'itq', 'supervised', 'split'):
            f = base / f'{method}.npz'
            if digest(f) != record['rows'][method]['sha256']:
                raise ValueError('Stability artifact hash changed')
            with np.load(f, allow_pickle=False) as raw:
                ap[method] = raw['ap'].copy()
                if abs(float(ap[method].mean()) - record['rows'][method]['map']) > 1e-6:
                    raise ValueError('Artifact mAP differs')
            values = record['rows'][method]
            row['rows'][method] = {key: values[key] for key in ('linear', 'mlp', 'map', 'recall')}
            result['methods'].setdefault(method, []).append(values['map'])
        row['paired_map'] = paired(ap['split'], ap['itq'])
        differences.append(row['paired_map']['mean'])
        result['splits'].append(row)
    rng = np.random.default_rng(20261127)
    differences = np.asarray(differences)
    bootstrap = differences[rng.integers(10, size=(10000, 10))].mean(1)
    result['joint_minus_itq'] = {'mean': float(differences.mean()),
                                 'split_sample_sd': float(differences.std(ddof=1)),
                                 'split_bootstrap_ci95': np.quantile(bootstrap, [.025, .975]).tolist(),
                                 'positive_splits': int((differences > 0).sum()), 'total_splits': 10}
    result['methods'] = {key: {'mean': float(np.mean(values)), 'split_sample_sd': float(np.std(values, ddof=1))}
                         for key, values in result['methods'].items()}
    result['complete'] = True
    (a.run / 'stability_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['joint_minus_itq'], indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    main(p.parse_args())
