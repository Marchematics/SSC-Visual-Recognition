"""Remote-only validation of primary predictions and default-rate decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_full_ssc import Hash
from ssc_residual_transfer import digest
from ssc_review_selection_20261127 import evaluate, bound


def close(actual, expected):
    if not np.allclose(actual, expected, atol=1e-7, rtol=0):
        raise ValueError('Raw artifact / reported metric mismatch')


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25)
    d = torch.device('cuda:0')
    result = {'complete': False, 'checked_prediction_artifacts': 0,
              'checked_default_candidate_artifacts': 0, 'locked_decisions_verified': 0,
              'source_hashes': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}}
    primary_base = a.run / 'primary_replay'
    primary = json.loads((primary_base / 'result.json').read_text())
    default_base = a.run / 'default_selection'
    default = json.loads((default_base / 'result.json').read_text())
    if not primary['complete'] or not default['complete']:
        raise ValueError('Incomplete primary or selection study')
    for seed in primary['seeds']:
        for method, row in seed['rows'].items():
            path = primary_base / f'{method}-{seed["seed"]}.npz'
            if digest(path) != row['sha256']:
                raise ValueError('Primary artifact changed')
            with np.load(path, allow_pickle=False) as raw:
                for name in ('linear', 'mlp', 'cosine', 'knn'):
                    close((raw[name] == raw['labels']).mean(), row['scores'][name])
                close(raw['fewshot'].mean(), row['scores']['fewshot'])
                close(raw['ap'].mean(), row['map'])
            result['checked_prediction_artifacts'] += 1
    result['input_hashes'] = {}
    for dataset, train_tag, test_tag in [('ImageNet-100','train','val'),
                                        ('CIFAR-100','cifar_train','cifar_test')]:
        report = default['datasets'][dataset]
        base = default_base / dataset
        decision = json.loads((base / 'decision.json').read_text())
        if not decision['selection_locked'] or any('test' in row for row in decision['rows'].values()):
            raise ValueError('Decision file includes test feedback')
        if decision['selected'] != report['selected']:
            raise ValueError('Decision changed after test evaluation')
        limits = report['simultaneous']['rows']
        valid = [k for k in (32,64,128) if limits[f'ssc_default-{k}']['within_method_upper95'] <= .01]
        if report['selected'] != (min(valid) if valid else None):
            raise ValueError('Selection differs from its calibration rule')
        result['locked_decisions_verified'] += 1
        result['input_hashes'][dataset] = {
            tag: [digest(a.data / f'{prefix}_{tag}.npy') for prefix in ('F','y')]
            for tag in (train_tag,test_tag)}
        features = torch.as_tensor(np.load(a.data / f'F_{test_tag}.npy', allow_pickle=False), device=d)
        labels = np.load(a.data / f'y_{test_tag}.npy', allow_pickle=False)
        for bits in (32,64,128):
            weights = torch.load(base / f'bits-{bits}.pt', map_location=d, weights_only=True)
            model = Hash(768,bits,hidden=256).to(d)
            model.load_state_dict(weights['sender'], strict=True)
            model.eval()
            x = (features - weights['mean']) / weights['std'] - weights['center']
            with torch.inference_mode():
                values = torch.cat([model(batch)[0] for batch in x.split(8192)])
            wire = np.packbits(values.cpu().numpy() > 0, axis=1)
            heads = {'linear':nn.Linear(bits,100).to(d),
                     'mlp':nn.Sequential(nn.Linear(bits,512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,100)).to(d)}
            for key, head in heads.items():
                head.load_state_dict(weights['heads'][key], strict=True)
                head.eval()
            scores = evaluate(values, labels, (heads,weights['head_mean'],weights['head_scale']))
            row = report['rows'][str(bits)]
            path = base / f'bits-{bits}_test.npz'
            if digest(path) != row['test_sha256']:
                raise ValueError('Default test artifact changed')
            with np.load(path,allow_pickle=False) as raw:
                if not np.array_equal(raw['wire'],wire):
                    raise ValueError('Default wire replay changed')
                close(raw['scores'],scores)
                close(scores.mean(1),row['test'])
                confidence = bound(raw['reference'],scores)
                close(confidence['upper95'],row['test_bound']['upper95'])
            if path.stat().st_mtime < decision['selection_locked_unix']:
                raise ValueError('Test artifact predates the locked decision')
            result['checked_default_candidate_artifacts'] += 1
    result['summary_hashes'] = {name:digest(a.run / name / 'result.json')
                                for name in ('primary_replay','default_selection')}
    result['complete'] = True
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('run','data','output'):
        p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
