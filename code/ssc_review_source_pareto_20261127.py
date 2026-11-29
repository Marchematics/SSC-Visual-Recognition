"""Remote-only source-side readouts for the fixed 80/20 new-class controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ssc_residual_transfer import Encoder, digest, message, receiver
from ssc_receiver_replay import retrieval, paired
from ssc_review_controls_20261127 import Projection, encode


def run(a):
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25)
    d = torch.device('cuda:0'); a.output.mkdir(exist_ok=False)
    result = {'complete': False, 'seeds': [], 'source_classes': 80, 'heldout_classes': 20,
              'receiver_steps': 1000, 'bits': 128, 'runner_sha256': digest(Path(__file__))}
    for seed in range(3):
        old = a.archive / 'replay/fixed' / f'unseen-{seed}'
        new = a.controls / f'seed-{seed}'
        report = json.loads((old / 'result.json').read_text())
        control = json.loads((new / 'result.json').read_text())
        if not report['complete'] or not control['complete'] or not control['wire_gate']:
            raise ValueError('Incomplete source encoder')
        classes = report['train_class_ids']
        if classes != control['source_class_ids']:
            raise ValueError('Changed class split')
        ck = torch.load(old / 'itq.pt', map_location=d, weights_only=True)
        x, v = [torch.as_tensor(np.load(a.data / f'F_{k}.npy', allow_pickle=False), device=d)
                for k in ('train', 'val')]
        y, vy = [np.load(a.data / f'y_{k}.npy', allow_pickle=False) for k in ('train', 'val')]
        sx, sv = np.isin(y, classes), np.isin(vy, classes)
        x, v = (x[sx] - ck['mean']) / ck['std'], (v[sv] - ck['mean']) / ck['std']
        labels = torch.as_tensor(np.searchsorted(classes, y[sx]), device=d)
        target = np.searchsorted(classes, vy[sv]); centered = ck['encoder']['center']
        state = tuple(ck['encoder'][key] for key in ('center', 'pca', 'rotated'))
        row = {'seed': seed, 'rows': {}}; ap_by_method = {}
        for method in ('clean', 'itq', 'supervised', 'split', 'llc', 'posterior', 'independent'):
            if method == 'clean':
                train, test = x, v
            elif method in ('itq', 'supervised', 'split'):
                model = Encoder(768, method, state).to(d).eval()
                weights = torch.load(old / f'{method}.pt', map_location=d, weights_only=True)
                model.load_state_dict(weights['encoder'], strict=True)
                train, _ = message(model, x); test, _ = message(model, v)
            else:
                weights = torch.load(new / f'{method}.pt', map_location=d, weights_only=True)
                if method == 'posterior': model = nn.Linear(768, 80).to(d)
                else: model = Projection(768, 64 if method == 'independent' else 128).to(d)
                model.load_state_dict(weights['model'], strict=True); model.eval()
                train, _ = encode(model, x - centered, method, state[2], 80)
                test, _ = encode(model, v - centered, method, state[2], 80)
            pred = {kind: receiver(train, labels, test, 80, seed, 1000, kind)
                    for kind in ('linear', 'mlp')}
            ap, rc = retrieval(test, vy[sv]); ap_by_method[method] = ap
            p = a.output / f'{method}-{seed}.npz'
            np.savez_compressed(p, labels=vy[sv], ap=ap, recall=rc, **pred)
            row['rows'][method] = {'linear': float((pred['linear'] == target).mean()),
                                   'mlp': float((pred['mlp'] == target).mean()),
                                   'map': float(ap.mean()), 'sha256': digest(p)}
            print('SOURCE', seed, method, row['rows'][method], flush=True)
        row['split_minus_independent_map'] = paired(ap_by_method['split'], ap_by_method['independent'])
        result['seeds'].append(row)
        (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    result['complete'] = True
    (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'archive', 'controls', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    run(p.parse_args())
