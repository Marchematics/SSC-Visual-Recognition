"""Remote-only paired summaries of completed SSC experiments; no fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): h.update(block)
    return h.hexdigest()


def paired(a, b):
    diff = np.asarray(a, dtype='f8') - np.asarray(b, dtype='f8')
    rng = np.random.default_rng(20261127); values = []
    for _ in range(100):
        values.extend(diff[rng.integers(len(diff), size=(100, len(diff)))].mean(1))
    return {'mean': float(diff.mean()), 'ci95': np.quantile(values, [.025, .975]).tolist()}


def main(a):
    result = {'complete': False, 'seeds': [], 'metrics': {}, 'paired_direct': [],
              'conditional_intervals': 'Fixed trained models and fixed per-split gallery; query resampling only',
              'resamples': 10000}
    for seed in range(3):
        p = a.archive / 'replay/fixed' / f'unseen-{seed}'
        r = json.loads((p / 'result.json').read_text())
        t = a.archive / 'target_metric' / f'seed-{seed}'
        m = json.loads((t / 'result.json').read_text())
        if not r['complete'] or not m['complete'] or r['seed'] != seed or m['seed'] != seed:
            raise ValueError('Incomplete or mismatched records')
        row = {'seed': seed, 'source_class_ids': r['train_class_ids'],
               'target_class_ids': r['test_class_ids'], 'rows': {}}
        aps = {}; query_order = None
        for method in ('clean', 'itq', 'supervised', 'split'):
            for base, meta, label in [(p, r, 'direct'), (t, m, 'target')]:
                f = base / f'{method}.npz'
                if digest(f) != meta['rows'][method]['sha256']:
                    raise ValueError('Saved prediction hash changed')
                with np.load(f, allow_pickle=False) as raw:
                    if label == 'direct':
                        labels = raw['labels']; aps[method] = raw['ap'].copy()
                        if abs(aps[method].mean() - r['rows'][method]['map']) > 1e-6:
                            raise ValueError('Direct AP summary mismatch')
                        if query_order is None: query_order = labels.copy()
                        if not np.array_equal(query_order, labels): raise ValueError('Direct query order mismatch')
                    elif not np.array_equal(query_order, raw['y']):
                        raise ValueError('Target query order mismatch')
            values = {'classification_linear': r['rows'][method]['linear'],
                      'classification_mlp': r['rows'][method]['mlp'],
                      'direct': r['rows'][method]['map'],
                      'linear_search': m['rows'][method]['linear_map'],
                      'neural_search': m['rows'][method]['mlp_map']}
            row['rows'][method] = values
            for key, value in values.items():
                result['metrics'].setdefault(method, {}).setdefault(key, []).append(value)
        direct = {'seed': seed, 'split_minus_itq': paired(aps['split'], aps['itq']),
                  'split_minus_supervised': paired(aps['split'], aps['supervised'])}
        row['paired_direct'] = direct; result['paired_direct'].append(direct)
        result['seeds'].append(row)
    for method, metrics in result['metrics'].items():
        for key, values in metrics.items():
            metrics[key] = {'mean': float(np.mean(values)), 'sample_sd': float(np.std(values, ddof=1)),
                            'values': values}
    changes = [r['split_minus_itq']['mean'] for r in result['paired_direct']]
    result['split_mean_difference'] = {'mean': float(np.mean(changes)),
                                       'sample_sd': float(np.std(changes, ddof=1)),
                                       'values': changes}
    result['complete'] = True
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'complete': True, 'split_mean_difference': result['split_mean_difference']}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
