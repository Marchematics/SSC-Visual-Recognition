"""Remote-only simultaneous calibration reanalysis and unified paired records."""
import argparse
import json
from pathlib import Path

import numpy as np

from ssc_review_existing_summary_20261127 import digest, paired

NAMES = ('linear', 'MLP', 'mAP', 'Recall@1')


def simultaneous(reference, candidates, labels, resamples=10000):
    keys = list(candidates)
    delta = np.stack([np.asarray(reference, dtype='f8') - candidates[key] for key in keys])
    means = delta.mean(2)
    groups = [np.flatnonzero(labels == value) for value in np.unique(labels)]
    if any(len(ids) != 50 for ids in groups):
        raise ValueError('Expected the stratified 50-per-class calibration design')
    rng = np.random.default_rng(20261127)
    errors = []
    methods = sorted({key.rsplit('-', 1)[0] for key in keys})
    method_ids = {m: [i for i, key in enumerate(keys) if key.rsplit('-', 1)[0] == m]
                  for m in methods}
    method_errors = {m: [] for m in methods}
    for _ in range(resamples // 20):
        ids = np.concatenate([rng.choice(group, size=(20, len(group)), replace=True)
                              for group in groups], axis=1)
        boot = delta[:, :, ids].mean(3)
        # Basic simultaneous upper limits need the error in the upper-limit
        # direction, mean minus bootstrap mean, across every candidate/receiver.
        centered = means[:, :, None] - boot
        errors.extend(centered.max(axis=(0, 1)))
        for method, positions in method_ids.items():
            method_errors[method].extend(centered[positions].max(axis=(0, 1)))
    critical = float(np.quantile(errors, .95))
    method_critical = {m: float(np.quantile(values, .95)) for m, values in method_errors.items()}
    rows = {}
    for i, key in enumerate(keys):
        rows[key] = {'unclipped_receiver_losses': means[i].tolist(),
                     'max_loss': max(0., float(means[i].max())),
                     'simultaneous_upper95': max(0., float(means[i].max() + critical)),
                     'within_method_upper95': max(0., float(means[i].max() +
                         method_critical[key.rsplit('-', 1)[0]])),
                     'limiting_receiver': NAMES[int(means[i].argmax())]}
    return {'critical95': critical, 'within_method_critical95': method_critical,
            'candidate_keys': keys, 'receiver_names': NAMES,
            'rows': rows, 'resamples': resamples,
            'bootstrap': 'shared indices, stratified within each calibration class',
            'coverage_target': 'all 12 fixed candidate messages and four receivers, conditional on fixed calibration gallery',
            'status': 'revised reanalysis, separate from original locked marginal decisions'}


def run(a):
    out = {'complete': False, 'selection': {}, 'paired_three': [],
           'resamples': 10000, 'bootstrap_seed': 20261127,
           'runner_sha256': digest(Path(__file__))}
    for dataset in ('ImageNet-100', 'CIFAR-100'):
        base = a.run / 'selection' / dataset
        record = json.loads((base / 'result.json').read_text())
        if not record['complete'] or not record['selection_locked']:
            raise ValueError('Incomplete original selection record')
        with np.load(base / 'reference_calibration.npz', allow_pickle=False) as raw:
            reference, labels = raw['scores'], raw['labels']
        candidates = {}
        for key in record['rows']:
            with np.load(base / f'{key}_calibration.npz', allow_pickle=False) as raw:
                if not np.array_equal(raw['labels'], labels):
                    raise ValueError('Calibration query order changed')
                candidates[key] = raw['scores'].astype('f8')
        report = simultaneous(reference, candidates, labels)
        report['selected'] = {}
        report['selected_within_method'] = {}
        for method in record['methods']:
            valid = [k for k in (32, 64, 128)
                     if report['rows'][f'{method}-{k}']['simultaneous_upper95'] <= .01]
            report['selected'][method] = min(valid) if valid else None
            valid_method = [k for k in (32, 64, 128)
                            if report['rows'][f'{method}-{k}']['within_method_upper95'] <= .01]
            report['selected_within_method'][method] = min(valid_method) if valid_method else None
        report['reference_calibration'] = reference.mean(1).tolist()
        report['reference_test'] = record['reference_test']
        report['original_marginal_selected'] = record['selected']
        report['original_selection_locked_unix'] = record['selection_locked_unix']
        report['original_selected_test_confirmation'] = {}
        for method, bits in record['selected'].items():
            if bits is None:
                report['original_selected_test_confirmation'][method] = 'no admissible candidate'
            else:
                upper = record['rows'][f'{method}-{bits}']['test_bound']['upper95']
                report['original_selected_test_confirmation'][method] = (
                    'test upper bound passes' if upper <= .01 else 'test upper bound exceeds tolerance')
        with np.load(base / 'partitions.npz', allow_pickle=False) as raw:
            report['calibration_training_row_ids'] = raw['calibration'].tolist()
            report['partition_sha256'] = digest(base / 'partitions.npz')
        out['selection'][dataset] = report
    for seed in range(3):
        old = a.archive / 'replay/fixed' / f'unseen-{seed}'
        new = a.run / 'heldout' / f'seed-{seed}'
        row = {'seed': seed, 'joint_minus_independent': {}}
        with np.load(old / 'split.npz', allow_pickle=False) as raw:
            joint_direct = raw['ap'].copy()
        with np.load(new / 'independent.npz', allow_pickle=False) as raw:
            row['joint_minus_independent']['direct'] = paired(joint_direct, raw['direct'])
            independent = {key: raw[key].copy() for key in ('linear_search', 'neural_search')}
        with np.load(a.archive / 'target_metric' / f'seed-{seed}/split.npz', allow_pickle=False) as raw:
            for actual, key in [('linear', 'linear_search'), ('mlp', 'neural_search')]:
                row['joint_minus_independent'][key] = paired(raw[actual], independent[key])
        out['paired_three'].append(row)
    # A single artifact/seed convention now supplies the overlapping three rows.
    stability = json.loads((a.run / 'stability_summary.json').read_text())
    publication = json.loads((a.run / 'publication_summary.json').read_text())
    for seed in range(3):
        stability['splits'][seed]['paired_map'] = publication['paired'][seed]['joint_vs_itq']
    out['unified_stability_summary'] = stability
    out['complete'] = True
    a.output.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({ds: r['selected'] for ds, r in out['selection'].items()}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'archive', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    run(p.parse_args())
