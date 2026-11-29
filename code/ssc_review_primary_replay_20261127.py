"""Remote-only matched inference-mode replay, retaining all archived scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_full_ssc import learn, codes
from ssc_struct_train import (Cos, _train_probe_mb, _knn_pred, load_full,
                              preprocess_pair)
from ssc_residual_transfer import digest
from ssc_receiver_replay import retrieval
from ssc_review_existing_summary_20261127 import paired


def episodes(train, y, test, vy, seed):
    rng = np.random.RandomState(seed)
    a = train / (np.linalg.norm(train, axis=1, keepdims=True) + 1e-9)
    q = test / (np.linalg.norm(test, axis=1, keepdims=True) + 1e-9)
    values = []
    for _ in range(400):
        classes = rng.choice(100, 5, replace=False)
        support, query, target = [], [], []
        for i, cls in enumerate(classes):
            fit = np.flatnonzero(y == cls)
            ev = np.flatnonzero(vy == cls)
            rng.shuffle(fit)
            rng.shuffle(ev)
            support.extend(fit[:5])
            query.extend(ev[:10])
            target.extend([i] * 10)
        score = q[query] @ a[support].T
        prediction = np.repeat(np.arange(5), 5)[score.argmax(1)]
        values.append(np.mean(prediction == target))
    return np.array(values)


def detailed_probes(train, y, test, vy, seed):
    torch.manual_seed(seed)
    mean, scale = train.mean(0), train.std(0) + 1e-8
    a, v = [torch.tensor((z - mean) / scale, dtype=torch.float32) for z in (train, test)]
    labels = torch.tensor(y, dtype=torch.long)
    predictions = {}
    for name, model in [('linear', lambda: torch.nn.Linear(128, 100)),
                         ('mlp', lambda: torch.nn.Sequential(torch.nn.Linear(128, 512),
                             torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(512, 100))),
                         ('cosine', lambda: Cos(128, 100))]:
        fitted = _train_probe_mb(model(), a, labels, seed=seed, steps=1000, lr=.003)
        if fitted.training:
            raise ValueError('Receiver must score in inference mode')
        with torch.inference_mode():
            predictions[name] = fitted(v).argmax(1).numpy()
    predictions['knn'] = _knn_pred(train, y, test)
    predictions['fewshot'] = episodes(train, y, test, vy, seed)
    scores = {key: float((value == vy).mean()) if key != 'fewshot' else float(value.mean())
              for key, value in predictions.items()}
    return scores, predictions


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25)
    device = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    x, y, v, vy = load_full(str(a.data))
    x, v = preprocess_pair(x, v)
    tx = torch.as_tensor(x, device=device)
    tv = torch.as_tensor(v, device=device)
    ty = torch.as_tensor(y, device=device)
    result = {'complete': False, 'bits': 128, 'width': 256,
              'protocol': 'fresh classifiers in inference mode; canonical SSC source-training recipe',
              'runner_sha256': digest(Path(__file__)), 'seeds': [], 'paired': {}}
    all_values = {'ssc': {}, 'llc': {}}
    for seed in range(3):
        row = {'seed': seed, 'rows': {}}
        model = learn(tx, ty, 128, 'family', seed=seed, epochs=60, bs=4096,
                      hidden=256, lam_bal=.1, lr=.005, wd=.0001, dev=device,
                      lam_cov=1., proto_w=1., proto_t=.1).eval()
        train, test = codes(model, tx), codes(model, tv)
        wire = {key: np.packbits(value > 0, axis=1)
                for key, value in [('train', train), ('test', test)]}
        for key, expected in [('train', train), ('test', test)]:
            if not np.array_equal(np.unpackbits(wire[key], axis=1).astype('f4') * 2 - 1, expected):
                raise ValueError('Replay packing changed the representation')
        torch.save(model.state_dict(), a.output / f'ssc-{seed}.pt')
        np.savez_compressed(a.output / f'ssc-wire-{seed}.npz', **wire)
        for method in ('ssc', 'llc'):
            if method == 'llc':
                base = a.run / 'llc_benchmark' / f'seed-{seed}'
                report = json.loads((base / 'result.json').read_text())
                with np.load(base / 'bits-128.npz', allow_pickle=False) as raw:
                    train, test = [np.unpackbits(raw[key], axis=1).astype('f4') * 2 - 1
                                   for key in ('train_wire', 'eval_wire')]
            scores, predictions = detailed_probes(train, y, test, vy, seed)
            if method == 'llc':
                for key in scores:
                    if abs(scores[key] - report['rows']['128']['scores'][key]) > 1e-10:
                        raise ValueError('Instrumentation changed the canonical readout: ' + key)
            ap, recall = retrieval(torch.as_tensor(test, device=device), vy)
            artifact = a.output / f'{method}-{seed}.npz'
            np.savez_compressed(artifact, labels=vy, ap=ap, recall=recall, **predictions)
            row['rows'][method] = {'scores': scores, 'map': float(ap.mean()),
                                   'recall': recall.mean(0).tolist(), 'sha256': digest(artifact)}
            for key, value in predictions.items():
                actual = value if key == 'fewshot' else (value == vy).astype('f8')
                all_values[method].setdefault(key, []).append(actual)
            print('PRIMARY REPLAY', seed, method, row['rows'][method], flush=True)
        result['seeds'].append(row)
        (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    for key in all_values['ssc']:
        result['paired'][key] = paired(np.mean(all_values['ssc'][key], axis=0),
                                       np.mean(all_values['llc'][key], axis=0))
    result['complete'] = True
    (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'data', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    run(p.parse_args())
