"""Evaluate independently trained classifiers and full-gallery retrieval of packed codes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ssc_residual_transfer import binary, digest, fit_itq, message, receiver, train_encoder, SPLITS


def retrieval(x, y):
    # Every query uses the full gallery. Randomize gallery IDs with a fixed
    # permutation so ordered class labels cannot break ties in a code's favor.
    perm = np.random.default_rng(2718).permutation(len(y))
    x = F.normalize(x[perm])
    y = torch.as_tensor(y[perm], device=x.device)
    total = torch.bincount(y)[y] - 1
    if bool((total < 1).any()):
        raise ValueError('Every query must have a relevant gallery item')
    aps, recalls = [], []
    denom = torch.arange(1, len(y) + 1, device=y.device)
    for start in range(0, len(y), 256):
        ids = torch.arange(start, min(start + 256, len(y)), device=x.device)
        s = x[ids] @ x.T
        s[torch.arange(len(ids), device=x.device), ids] = -torch.inf
        p = s.argsort(dim=1, descending=True, stable=True)
        rel = (y[ids, None] == y[p]) & (p != ids[:, None])
        aps.append(((rel * rel.cumsum(1) / denom).sum(1) / total[ids]).cpu().numpy())
        recalls.append(torch.stack([rel[:, :k].any(1) for k in (1, 5, 10)], 1).cpu().numpy())
    # Keep saved per-query values aligned with the caller's image order.
    inverse = np.argsort(perm)
    return np.concatenate(aps)[inverse], np.concatenate(recalls)[inverse]


def paired(a, b):
    diff = a - b
    rng = np.random.default_rng(4831)
    vals = np.concatenate([diff[rng.integers(len(a), size=(100, len(a)))].mean(1) for _ in range(30)])
    return {'mean': float(diff.mean()), 'ci95': np.quantile(vals, [.025, .975]).tolist()}


def main(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    d = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    r = dict(complete=False, dataset=a.dataset, seed=a.seed, train_labels=a.train_labels,
             epochs=a.epochs, steps=a.steps, rows={}, input_hashes={}, torch=torch.__version__,
             runner_sha256=digest(Path(__file__)), shared_sha256=digest(Path(__file__).with_name('ssc_residual_transfer.py')))

    def save():
        p = a.output / 'result.partial'
        p.write_text(json.dumps(r, indent=2) + '\n')
        p.replace(a.output / 'result.json')

    def load(tag):
        f, l = [a.data / f'{k}_{tag}.npy' for k in ('F', 'y')]
        x, y = np.load(f, allow_pickle=False), np.load(l, allow_pickle=False)
        if x.shape != (len(y), 768) or y.ndim != 1 or not np.isfinite(x).all():
            raise ValueError('Invalid feature data')
        r['input_hashes'][tag] = [digest(f), digest(l)]
        return x.astype('f4', copy=False), y.astype('i8', copy=False)

    x, y = load(SPLITS[a.dataset][0]); t, ty = load(SPLITS[a.dataset][1])
    all_classes = np.unique(y)
    train_mask, eval_mask = np.ones(len(y), bool), np.ones(len(ty), bool)
    if a.train_labels is not None:
        if not 0 < a.train_labels < len(all_classes):
            raise ValueError('Expected a proper training label subset')
        known = np.sort(np.random.default_rng(6700 + a.seed).permutation(all_classes)[:a.train_labels])
        train_mask, eval_mask = np.isin(y, known), ~np.isin(ty, known)
        r['train_class_ids'] = known.tolist()
        r['test_class_ids'] = np.unique(ty[eval_mask]).tolist()
        readout_mask = ~train_mask
    else:
        readout_mask = train_mask
    x = torch.as_tensor(x, device=d)
    t = torch.as_tensor(t[eval_mask], device=d)
    ty = ty[eval_mask]
    mean = x[train_mask].mean(0)
    std = x[train_mask].std(0, unbiased=False).clamp_min(1e-6)
    x, t = (x - mean) / std, (t - mean) / std
    sx = x[train_mask]
    sy = np.searchsorted(np.unique(y[train_mask]), y[train_mask])
    readout_labels = np.unique(y[readout_mask])
    head_y = torch.as_tensor(np.searchsorted(readout_labels, y[readout_mask]), device=d)
    vy = np.searchsorted(readout_labels, ty)
    state = fit_itq(sx, a.seed)
    for m in ('clean', *a.methods):
        if m == 'clean':
            train, test, wires = x[readout_mask], t, {}
        else:
            net = train_encoder(sx, torch.as_tensor(sy, device=d), m, state, a.seed, a.epochs,
                                nclass=len(np.unique(sy)))
            train, wa = message(net, x[readout_mask]); test, wb = message(net, t)
            wires = dict(train_wire=wa, eval_wire=wb)
            torch.save(dict(encoder=net.state_dict(), mean=mean, std=std), a.output / f'{m}.pt')
        preds = {k: receiver(train, head_y, test, len(readout_labels), a.seed, a.steps, k)
                 for k in ('linear', 'mlp')}
        ap, recall = retrieval(test, ty)
        if m == 'clean':
            clean_ap = ap
        f = a.output / (m + '.npz')
        np.savez_compressed(f, labels=ty, ap=ap, recall=recall, **preds, **wires)
        r['rows'][m] = dict(linear=float((preds['linear'] == vy).mean()), mlp=float((preds['mlp'] == vy).mean()),
                            map=float(ap.mean()), recall=recall.mean(0).tolist(), map_delta=paired(ap, clean_ap), sha256=digest(f))
        print(m, r['rows'][m], flush=True)
        save()
    r['complete'] = True
    save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=list(SPLITS), required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--train-labels', type=int)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--methods', nargs='+', choices=['itq', 'supervised', 'split'], default=['itq', 'supervised', 'split'])
    main(p.parse_args())
