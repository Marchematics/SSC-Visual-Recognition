"""Remote-only bind exported scalar scores to saved per-query outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root
    runs = root / 'runs'
    joint = runs / 'ssc_strengthen_initialization_20261128/experiment'
    controls = runs / 'ssc_strengthen_aug_controls_20261128/experiment'
    readers = runs / 'ssc_strengthen_source_readers_20261128'
    labels = np.load(root / 'data/icm/ssc/y_val.npy')
    result = {'complete': False, 'rows': [], 'export_bindings': {}}
    sources = [(joint, joint / 'result.json'), (controls, controls / 'result.json'),
               (readers / 'part0', readers / 'part0/result.json'),
               (readers / 'part1', readers / 'part1/result.json')]
    for directory, source in sources:
        record = json.loads(source.read_text())
        assert record['complete']
        result['export_bindings'][str(source.relative_to(runs))] = digest(source)
        for row in record['rows']:
            seed, method = row['seed'], row['method']
            meta = json.loads((runs / f'ssc_review_20261127/causal_pairs/ImageNet100-seed-{seed}/partition.json').read_text())
            expected = np.searchsorted(meta['source_classes'], labels[meta['source_queries']])
            path = directory / f'{method}-{seed}.npz'
            with np.load(path, allow_pickle=False) as saved:
                score_key = 'source_mlp' if 'source_mlp' in row else 'source_linear'
                assert abs(float((saved['source_prediction'] == expected).mean()) - row[score_key]) < 2e-7
                fields = {'source_neural_map': 'source_neural_ap', 'later_neural_map': 'later_neural_ap'} if score_key == 'source_mlp' else {
                    'source_mixed_map': 'source_ap', 'later_mixed_map': 'later_ap', 'MLP_search_map': 'neural_ap'}
                for scalar, array in fields.items():
                    if scalar in row:
                        assert np.isfinite(saved[array]).all()
                        assert abs(float(saved[array].mean()) - row[scalar]) < 2e-7
            result['rows'].append({'seed': seed, 'method': method, 'profile': score_key,
                                   'scalars_match_saved_outcomes': True, 'artifact_sha256': digest(path)})
    assert len(result['rows']) == 80
    for source in (joint / 'verification.json', joint / 'selection.json', joint / 'decision.json'):
        result['export_bindings'][str(source.relative_to(runs))] = digest(source)
    result['complete'] = True
    (joint / 'scalar_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print('VERIFIED 80 scalar rows against saved per-query outcomes')


if __name__ == '__main__':
    main()
