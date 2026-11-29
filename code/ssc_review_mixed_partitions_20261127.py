"""Remote-only ten-partition direct search in the complete mixed archive."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ssc_residual_transfer import Encoder, digest, message
from ssc_receiver_replay import retrieval
from ssc_review_existing_summary_20261127 import paired


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25)
    d = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    raw = torch.as_tensor(np.load(a.data / 'F_val.npy', allow_pickle=False), device=d)
    labels = np.load(a.data / 'y_val.npy', allow_pickle=False)
    result = {'complete': False, 'seeds': [], 'resamples': 10000,
              'runner_sha256': digest(Path(__file__))}
    mixed = json.loads((a.run / 'mixed_gallery/result.json').read_text())
    if not mixed['complete']:
        raise ValueError('Incomplete common mixed-gallery cohort')
    for seed in range(10):
        base = (a.archive / 'replay/fixed' / f'unseen-{seed}' if seed < 3 else
                a.run / 'stability' / f'seed-{seed}')
        record = json.loads((base / 'result.json').read_text())
        if not record['complete'] or [digest(a.data / f'{p}_val.npy') for p in ('F', 'y')] != record['input_hashes']['val']:
            raise ValueError('Changed validation cohort')
        mask = np.isin(labels, record['test_class_ids'])
        ck = torch.load(base / 'itq.pt', map_location=d, weights_only=True)
        features = (raw - ck['mean']) / ck['std']
        state = tuple(ck['encoder'][key] for key in ('center', 'pca', 'rotated'))
        row = {'seed': seed, 'target_class_ids': record['test_class_ids'], 'rows': {}}
        aps = {}
        for method in ('itq', 'supervised', 'split'):
            model = Encoder(768, method, state).to(d)
            model.load_state_dict(torch.load(base / f'{method}.pt', map_location=d,
                                             weights_only=True)['encoder'], strict=True)
            model.eval()
            query, wire = message(model, features[mask])
            with np.load(base / f'{method}.npz', allow_pickle=False) as saved:
                if not np.array_equal(wire, saved['eval_wire']):
                    raise ValueError('Stored query bytes changed')
            other, _ = message(model, features[~mask])
            gallery = torch.empty((len(labels), 128), device=d)
            gallery[mask], gallery[~mask] = query, other
            ap, recall = retrieval(gallery, labels)
            aps[method] = ap[mask]
            if seed < 3 and abs(float(aps[method].mean()) - mixed['seeds'][seed]['rows'][method]['direct']) > 1e-7:
                raise ValueError('Common mixed-gallery endpoint changed')
            artifact = a.output / f'{method}-{seed}.npz'
            np.savez_compressed(artifact, query_ids=np.flatnonzero(mask), ap=ap[mask], recall=recall[mask])
            row['rows'][method] = {'map': float(aps[method].mean()), 'sha256': digest(artifact)}
        row['paired'] = paired(aps['split'], aps['itq'])
        result['seeds'].append(row)
        print('MIXED PARTITION', seed, row, flush=True)
    differences = np.array([r['paired']['mean'] for r in result['seeds']])
    rng = np.random.default_rng(20261127)
    boots = differences[rng.integers(10, size=(10000, 10))].mean(1)
    result['joint_minus_itq'] = {'mean': float(differences.mean()),
                                'split_sample_sd': float(differences.std(ddof=1)),
                                'split_bootstrap_ci95': np.quantile(boots, [.025, .975]).tolist(),
                                'positive_splits': int((differences > 0).sum())}
    result['complete'] = True
    (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'archive', 'data', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    run(p.parse_args())
