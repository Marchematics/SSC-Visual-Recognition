"""Remote-only reconciliation; export bounded scalar records, never arrays."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from ssc_review_existing_summary_20261127 import digest


def completed(path):
    result = json.loads(path.read_text())
    if not result['complete']:
        raise ValueError('Incomplete study: ' + str(path))
    return result


def equal(a, b):
    if not np.allclose(a, b, atol=1e-6, rtol=0):
        raise ValueError('Stored scalar differs from its artifact')


def run(a):
    out = {'complete': False, 'checked_artifacts': 0,
           'runner_sha256': digest(Path(__file__)), 'mixed_gallery': None,
           'llc_benchmark': [], 'simultaneous': None, 'mixed_partitions': None}
    mixed = completed(a.run / 'mixed_gallery/result.json')
    labels = np.load(a.data / 'y_val.npy', allow_pickle=False)
    for row in mixed['seeds']:
        query_ids = np.flatnonzero(np.isin(labels, row['target_class_ids']))
        for method, scores in row['rows'].items():
            path = a.run / 'mixed_gallery' / f'{method}-{row["seed"]}.npz'
            if digest(path) != scores['sha256']:
                raise ValueError('Mixed artifact changed')
            with np.load(path, allow_pickle=False) as raw:
                if not np.array_equal(raw['query_ids'], query_ids):
                    raise ValueError('Wrong query IDs')
                for key in ('direct', 'linear_search', 'neural_search'):
                    equal(raw[key].mean(), scores[key])
            out['checked_artifacts'] += 1
    out['mixed_gallery'] = mixed
    for seed in range(3):
        base = a.run / 'llc_benchmark' / f'seed-{seed}'
        report = completed(base / 'result.json')
        if report['seed'] != seed or set(report['rows']) != {'16', '32', '64', '128'}:
            raise ValueError('Wrong LLC benchmark cohort')
        for bits, row in report['rows'].items():
            path = base / f'bits-{bits}.npz'
            if digest(path) != row['artifact_sha256']:
                raise ValueError('LLC artifact changed')
            with np.load(path, allow_pickle=False) as raw:
                for key, n in [('train_wire', 126689), ('eval_wire', 5000)]:
                    if raw[key].shape != (n, int(bits) // 8) or raw[key].dtype != np.uint8:
                        raise ValueError('LLC message shape changed')
                equal(raw['ap'].mean(), row['map'])
                equal(raw['recall'].mean(0), row['recall'])
            for key in ('linear', 'mlp', 'cosine', 'knn', 'fewshot'):
                if not 0 <= row['scores'][key] <= 1:
                    raise ValueError('Classifier score is outside [0,1]')
            out['checked_artifacts'] += 1
        out['llc_benchmark'].append(report)
    simultaneous = completed(a.run / 'simultaneous_summary.json')
    for report in simultaneous['selection'].values():
        for method, bits in report['selected_within_method'].items():
            valid = [k for k in (32, 64, 128)
                     if report['rows'][f'{method}-{k}']['within_method_upper95'] <= .01]
            if bits != (min(valid) if valid else None):
                raise ValueError('Simultaneous selection mismatch')
        for row in report['rows'].values():
            if row['simultaneous_upper95'] + 1e-10 < row['within_method_upper95']:
                raise ValueError('Nested coverage scopes reversed')
    out['simultaneous'] = simultaneous
    partitions = completed(a.run / 'mixed_partitions/result.json')
    for record in partitions['seeds']:
        for method, row in record['rows'].items():
            path = a.run / 'mixed_partitions' / f'{method}-{record["seed"]}.npz'
            if digest(path) != row['sha256']:
                raise ValueError('Mixed partition artifact changed')
            with np.load(path, allow_pickle=False) as raw:
                equal(raw['ap'].mean(), row['map'])
            out['checked_artifacts'] += 1
    out['mixed_partitions'] = partitions
    out['versions'] = {key: importlib.metadata.version(key) for key in ('torch', 'numpy', 'timm')}
    out['feature_hashes'] = {tag: [digest(a.data / f'{prefix}_{tag}.npy') for prefix in ('F', 'y')]
                             for tag in ('train', 'val')}
    out['source_hashes'] = {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}
    out['complete'] = True
    a.output.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'complete': True, 'checked_artifacts': out['checked_artifacts'],
                      'output_bytes': a.output.stat().st_size}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'data', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    run(p.parse_args())
