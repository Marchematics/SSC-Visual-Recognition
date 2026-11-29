"""Remote artifact reconciliation and fixed-gallery publication intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ssc_residual_transfer import digest
from ssc_review_selection_20261127 import heads, evaluate, bound
from ssc_receiver_replay import retrieval


def close(actual, expected, name, atol=1e-6):
    if not np.allclose(actual, expected, atol=atol, rtol=0):
        raise ValueError('Scalar/artifact mismatch: ' + name)


def paired(a, b):
    delta = np.asarray(a, dtype='f8') - np.asarray(b, dtype='f8')
    rng = np.random.default_rng(20261127); means = []
    for _ in range(100):
        means.extend(delta[rng.integers(len(delta), size=(100, len(delta)))].mean(1))
    return {'mean': float(delta.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist()}


def main(a):
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25); device = torch.device('cuda:0')
    output = {'complete': False, 'heldout': [], 'selection': {}, 'paired': [],
              'resamples': 10000, 'conditional_on': 'fixed models, fixed galleries',
              'checked_artifacts': 0, 'runner_sha256': digest(Path(__file__))}
    for seed in range(3):
        p = a.run / 'heldout' / f'seed-{seed}'
        r = json.loads((p / 'result.json').read_text())
        old = a.archive / 'replay/fixed' / f'unseen-{seed}'
        old_r = json.loads((old / 'result.json').read_text())
        if not r['complete'] or not r['wire_gate'] or r['target_class_ids'] != old_r['test_class_ids']:
            raise ValueError('Invalid held-out run')
        with np.load(old / 'split.npz', allow_pickle=False) as raw:
            expected_prefix = {k: raw[k][:, :8].copy() for k in ('train_wire', 'eval_wire')}
        for method, row in r['rows'].items():
            f = p / f'{method}.npz'
            if digest(f) != row['artifact_sha256']: raise ValueError('Changed held-out artifact')
            with np.load(f, allow_pickle=False) as raw:
                labels = np.searchsorted(r['target_class_ids'], raw['labels'])
                for metric in ('linear', 'mlp'): close((raw[metric] == labels).mean(), row[metric], method)
                for metric in ('direct', 'linear_search', 'neural_search'):
                    close(raw[metric].mean(), row[metric], method)
                for key in ('train_wire', 'eval_wire'):
                    if raw[key].shape[1] != 16 or raw[key].dtype != np.uint8:
                        raise ValueError('Wrong 128-bit message')
                    if method == 'independent' and not np.array_equal(raw[key][:, :8], expected_prefix[key]):
                        raise ValueError('Independent control changed the fixed sketch')
            output['checked_artifacts'] += 1
        # Preserve original runner records on the server. Publication intervals
        # are recomputed below with a single, explicit 10,000-draw convention.
        public = json.loads(json.dumps(r))
        for row in public['rows'].values(): row.pop('paired_vs_itq', None)
        output['heldout'].append(public)
        direct_refs = {}
        for method in ('itq', 'split'):
            with np.load(old / f'{method}.npz', allow_pickle=False) as raw:
                codes = torch.as_tensor(np.unpackbits(raw['eval_wire'], axis=1).astype('f4') * 2 - 1,
                                        device=device)
                direct_refs[method], _ = retrieval(codes, raw['labels'])
                close(direct_refs[method].mean(), old_r['rows'][method]['map'], 'replayed direct mAP')
        pairs = {'seed': seed, 'rows': {}}
        for method in ('llc', 'posterior', 'independent'):
            with np.load(p / f'{method}.npz', allow_pickle=False) as raw:
                pairs['rows'][method] = {'direct_vs_itq': paired(raw['direct'], direct_refs['itq']),
                                         'direct_vs_joint': paired(raw['direct'], direct_refs['split'])}
        pairs['joint_vs_itq'] = paired(direct_refs['split'], direct_refs['itq'])
        output['paired'].append(pairs)
    source = json.loads((a.run / 'source_pareto/result.json').read_text())
    if not source['complete'] or len(source['seeds']) != 3: raise ValueError('Incomplete source readouts')
    output['source_pareto'] = source
    for row in source['seeds']:
        for method, item in row['rows'].items():
            f = a.run / 'source_pareto' / f'{method}-{row["seed"]}.npz'
            if digest(f) != item['sha256']: raise ValueError('Source artifact changed')
            with np.load(f, allow_pickle=False) as raw:
                close(raw['ap'].mean(), item['map'], 'source map')
            output['checked_artifacts'] += 1
    for dataset, train_tag in [('ImageNet-100', 'train'), ('CIFAR-100', 'cifar_train')]:
        p = a.run / 'selection' / dataset; r = json.loads((p / 'result.json').read_text())
        if not r['complete'] or not r['selection_locked']: raise ValueError('Selection not locked')
        with np.load(p / 'partitions.npz', allow_pickle=False) as part:
            fit, cal = part['fit'], part['calibration']
        if len(np.intersect1d(fit, cal)) or len(np.unique(cal)) != len(cal):
            raise ValueError('Calibration overlaps fitting')
        ck = torch.load(p / 'itq-32.pt', weights_only=True, map_location=device)
        x = torch.as_tensor(np.load(a.data / f'F_{train_tag}.npy', allow_pickle=False), device=device)
        labels = np.load(a.data / f'y_{train_tag}.npy', allow_pickle=False)
        x = (x - ck['mean']) / ck['std'] - ck['center']
        fitted = heads(x[fit], torch.as_tensor(labels[fit], device=device), 100, r['seed'])
        reference = evaluate(x[cal], labels[cal], fitted)
        close(reference.mean(1), r['reference_calibration'], 'calibration reference')
        np.savez_compressed(p / 'reference_calibration.npz', scores=reference, labels=labels[cal])
        for method in r['methods']:
            valid = [k for k in (32, 64, 128) if r['rows'][f'{method}-{k}']['calibration_bound']['upper95'] <= .01]
            if r['selected'][method] != (min(valid) if valid else None):
                raise ValueError('Decision differs from calibration rule')
        for key, row in r['rows'].items():
            with np.load(p / f'{key}_calibration.npz', allow_pickle=False) as raw:
                b = bound(reference, raw['scores'])
                close(b['upper95'], row['calibration_bound']['upper95'], key + ' calibration interval', 1e-9)
            f = p / f'{key}_test.npz'
            if digest(f) != row['test_sha256']: raise ValueError('Test artifact changed')
            with np.load(f, allow_pickle=False) as raw:
                close(raw['scores'].mean(1), row['test'], key + ' test means')
                b = bound(raw['reference'], raw['scores'])
                close(b['upper95'], row['test_bound']['upper95'], key + ' test interval', 1e-9)
            output['checked_artifacts'] += 2
        output['selection'][dataset] = r
    output['complete'] = True
    (a.run / 'publication_summary.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'complete': True, 'checked_artifacts': output['checked_artifacts'],
                      'selected': {ds: r['selected'] for ds, r in output['selection'].items()}}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'archive', 'data'): p.add_argument('--' + key, type=Path, required=True)
    main(p.parse_args())
