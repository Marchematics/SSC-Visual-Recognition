"""Remote-only mixed-archive replay of the seven already frozen senders."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ssc_residual_transfer import Encoder, digest, message
from ssc_receiver_replay import retrieval
from ssc_target_metric_replay import fit as fit_search
from ssc_review_controls_20261127 import Projection, encode
from ssc_review_existing_summary_20261127 import paired


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25)
    d = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    result = {'complete': False, 'gallery_images': 5000, 'query_images': 1000,
              'gallery_classes': 100, 'query_classes': 20, 'sender_training': False,
              'runner_sha256': digest(Path(__file__)), 'seeds': [], 'resamples': 10000}
    for seed in range(3):
        old = a.archive / 'replay/fixed' / f'unseen-{seed}'
        new = a.run / 'heldout' / f'seed-{seed}'
        record = json.loads((old / 'result.json').read_text())
        control = json.loads((new / 'result.json').read_text())
        if not record['complete'] or not control['complete'] or not control['wire_gate']:
            raise ValueError('Incomplete frozen sender')
        labels = {tag: np.load(a.data / f'y_{tag}.npy', allow_pickle=False)
                  for tag in ('train', 'val')}
        features = {}
        for tag in ('train', 'val'):
            paths = [a.data / f'{prefix}_{tag}.npy' for prefix in ('F', 'y')]
            if [digest(f) for f in paths] != record['input_hashes'][tag]:
                raise ValueError('Frozen data changed')
            features[tag] = torch.as_tensor(np.load(paths[0], allow_pickle=False), device=d)
        classes = record['test_class_ids']
        tm = np.isin(labels['train'], classes)
        vm = np.isin(labels['val'], classes)
        if vm.sum() != 1000 or len(vm) != 5000:
            raise ValueError('Wrong query/gallery size')
        ck = torch.load(old / 'itq.pt', map_location=d, weights_only=True)
        x, v = [(features[tag] - ck['mean']) / ck['std'] for tag in ('train', 'val')]
        state = tuple(ck['encoder'][key] for key in ('center', 'pca', 'rotated'))
        y = torch.as_tensor(np.searchsorted(classes, labels['train'][tm]), device=d)
        row = {'seed': seed, 'rows': {}, 'target_class_ids': classes,
               'target_message_gate': True, 'filtered_gallery_gate': True}
        aps = {}
        for method in ('clean', 'itq', 'supervised', 'llc', 'posterior', 'independent', 'split'):
            if method == 'clean':
                train, target, source = x[tm], v[vm], v[~vm]
            else:
                legacy = method in ('itq', 'supervised', 'split')
                weights = torch.load((old if legacy else new) / f'{method}.pt',
                                     map_location=d, weights_only=True)
                if legacy:
                    model = Encoder(768, method, state).to(d)
                    model.load_state_dict(weights['encoder'], strict=True)
                    model.eval()
                    train, tw = message(model, x[tm])
                    target, vw = message(model, v[vm])
                    source, _ = message(model, v[~vm])
                else:
                    model = (nn.Linear(768, 80) if method == 'posterior' else
                             Projection(768, 64 if method == 'independent' else 128)).to(d)
                    model.load_state_dict(weights['model'], strict=True)
                    model.eval()
                    train, tw = encode(model, x[tm] - state[0], method, state[2], 80)
                    target, vw = encode(model, v[vm] - state[0], method, state[2], 80)
                    source, _ = encode(model, v[~vm] - state[0], method, state[2], 80)
                with np.load((old if legacy else new) / f'{method}.npz', allow_pickle=False) as raw:
                    if not np.array_equal(tw, raw['train_wire']):
                        raise ValueError('Target training bytes changed')
                    if not np.array_equal(vw, raw['eval_wire']):
                        raise ValueError('Stored target messages changed')
            within, _ = retrieval(target, labels['val'][vm])
            expected = (record['rows'][method]['map'] if method in record['rows'] else
                        control['rows'][method]['direct'])
            if abs(float(within.mean()) - expected) > 1e-6:
                raise ValueError('Original filtered-gallery result changed')
            gallery = torch.empty((len(v), target.shape[1]), device=d)
            gallery[vm], gallery[~vm] = target, source
            scores = {}
            for kind in ('direct', 'linear_search', 'neural_search'):
                embeddings = gallery if kind == 'direct' else fit_search(
                    train, y, gallery, 20, seed, 'linear' if kind == 'linear_search' else 'mlp')
                ap, recalls = retrieval(embeddings, labels['val'])
                scores[kind] = ap[vm]
                if kind == 'direct':
                    direct_recall = recalls[vm].mean(0).tolist()
            artifact = a.output / f'{method}-{seed}.npz'
            np.savez_compressed(artifact, query_ids=np.flatnonzero(vm),
                                query_labels=labels['val'][vm], **scores)
            aps[method] = scores
            row['rows'][method] = {key: float(value.mean()) for key, value in scores.items()}
            row['rows'][method].update(recall=direct_recall, sha256=digest(artifact))
            print('MIXED', seed, method, row['rows'][method], flush=True)
        row['paired'] = {baseline: {key: paired(aps['split'][key], aps[baseline][key])
                                    for key in aps['split']}
                         for baseline in ('itq', 'independent', 'llc')}
        result['seeds'].append(row)
        (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    result['complete'] = True
    (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'archive', 'run', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    run(p.parse_args())
