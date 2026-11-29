"""Remote-only finite-rate selection with separate fitting, calibration and test rows."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ssc_residual_transfer import binary, digest
from ssc_receiver_replay import retrieval
from ssc_transfer_committee import csq_centers
from ssc_review_controls_20261127 import fit_llc, ste


def calibration_rows(y, seed=20261127, per_class=50):
    rng = np.random.default_rng(seed)
    ids = np.concatenate([rng.permutation(np.flatnonzero(y == label))[:per_class]
                          for label in np.unique(y)])
    fit = np.setdiff1d(np.arange(len(y)), ids)
    if len(np.intersect1d(fit, ids)) or len(ids) != per_class * len(np.unique(y)):
        raise ValueError('Invalid calibration partition')
    return fit, np.sort(ids)


def itq_basis(x, bits, seed):
    _, vectors = torch.linalg.eigh(x.T @ x / len(x))
    pca = vectors[:, -bits:].flip(1).contiguous(); z = x @ pca
    generator = torch.Generator(device=x.device).manual_seed(seed)
    rotation, _ = torch.linalg.qr(torch.randn(bits, bits, device=x.device, generator=generator))
    for _ in range(30):
        u, _, vh = torch.linalg.svd(z.T @ binary(z @ rotation), full_matrices=False)
        rotation = u @ vh
    return pca @ rotation


class Residual(nn.Module):
    def __init__(self, basis):
        super().__init__(); self.register_buffer('basis', basis)
        self.proj = nn.Sequential(nn.Linear(768, 2048), nn.GELU(), nn.Linear(2048, basis.shape[1]))
        nn.init.zeros_(self.proj[-1].weight); nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x):
        return x @ self.basis + .15 * self.proj(x)


def train_code(x, y, basis, method, seed, epochs):
    torch.manual_seed(seed); bits = basis.shape[1]; classes = int(y.max()) + 1
    model = Residual(basis).to(x.device)
    if method == 'llc':
        model, _ = fit_llc(x, y, classes, bits, seed, epochs, model=model)
        return model
    proto = nn.Parameter(torch.randn(classes, bits, device=x.device) * .01)
    opt = torch.optim.AdamW([*model.parameters(), proto], lr=.002, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0002)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    centers = torch.as_tensor(csq_centers(classes, bits, seed), device=x.device)
    for epoch in range(epochs):
        for ids in torch.randperm(len(y), device=x.device, generator=rng).split(2048):
            z = model(x[ids]); labels = y[ids]
            if method == 'cosine':
                q = ste(z)
                loss = F.cross_entropy(10 * F.normalize(q) @ F.normalize(proto).T, labels)
            else:
                soft = z.tanh(); half = len(ids) // 2
                loss = F.binary_cross_entropy((soft + 1) / 2, (centers[labels] + 1) / 2)
                if half:
                    logits = (10 / bits) * (soft[:half] @ soft[half:].T)
                    loss += .1 * F.binary_cross_entropy_with_logits(
                        logits, (labels[:half, None] == labels[half:]).float())
                loss += .01 * (soft.abs() - 1).square().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        scheduler.step()
        if epoch in (0, epochs - 1):
            print('TRAIN', method, bits, epoch + 1, float(loss.detach()), flush=True)
    return model.eval()


@torch.no_grad()
def message(x, basis, model):
    signs = torch.cat([binary(batch @ basis if model is None else model(batch))
                       for batch in x.split(8192)])
    wire = np.packbits(signs.cpu().numpy() > 0, axis=1)
    decoded = np.unpackbits(wire, axis=1).astype('f4') * 2 - 1
    if not np.array_equal(decoded, signs.cpu().numpy()) or wire.shape[1] != basis.shape[1] // 8:
        raise ValueError('Invalid serialized candidate')
    return torch.as_tensor(decoded, device=x.device), wire


def heads(x, y, classes, seed):
    mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
    normalized = (x - mean) / scale; result = {}
    for kind in ('linear', 'mlp'):
        torch.manual_seed(seed)
        model = (nn.Linear(x.shape[1], classes) if kind == 'linear' else nn.Sequential(
            nn.Linear(x.shape[1], 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, classes))).to(x.device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
        rng = torch.Generator(device=x.device).manual_seed(seed + 999); steps = 0
        while steps < 1000:
            for ids in torch.randperm(len(y), device=x.device, generator=rng).split(4096):
                loss = F.cross_entropy(model(normalized[ids]), y[ids])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); steps += 1
                if steps == 1000: break
        result[kind] = model.eval()
    return result, mean, scale


@torch.no_grad()
def evaluate(x, labels, fitted):
    models, mean, scale = fitted
    values = {kind: np.concatenate([model((batch - mean) / scale).argmax(1).cpu().numpy()
                                   for batch in x.split(8192)]) == labels
              for kind, model in models.items()}
    ap, rc = retrieval(x, labels)
    scores = np.stack([values['linear'], values['mlp'], ap, rc[:, 0]])
    return scores


def bound(clean, candidate):
    diff = np.asarray(clean, dtype='f8') - np.asarray(candidate, dtype='f8')
    rng = np.random.default_rng(20261127); maxima = []
    for _ in range(100):
        ids = rng.integers(diff.shape[1], size=(100, diff.shape[1]))
        maxima.extend(np.maximum(0, diff[:, ids].mean(2).max(0)))
    means = diff.mean(1)
    return {'losses': means.tolist(), 'limiting_receiver':
            ['linear', 'mlp', 'mAP', 'Recall@1'][int(means.argmax())],
            'max_loss': max(0., float(means.max())),
            'upper95': float(np.quantile(maxima, .95))}


def run(a):
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    device = torch.device('cuda:0'); a.output.mkdir(exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(.25)
    r = dict(complete=False, dataset=a.dataset, seed=a.seed, methods=a.methods,
             candidates=[32, 64, 128], tolerance=.01, calibration_per_class=50,
             split_seed=20261127, selection_locked=False, rows={}, selected={},
             source_epochs=60, llc_epochs=120, receiver_steps=1000,
             input_hashes={}, runner_sha256=digest(Path(__file__)), start_unix=time.time())

    def save():
        p = a.output / 'result.partial'; p.write_text(json.dumps(r, indent=2) + '\n')
        p.replace(a.output / 'result.json')

    train_tag, test_tag = ('train', 'val') if a.dataset == 'ImageNet-100' else ('cifar_train', 'cifar_test')
    def load(tag):
        f, p = [a.data / f'{prefix}_{tag}.npy' for prefix in ('F', 'y')]
        r['input_hashes'][tag] = [digest(f), digest(p)]
        x, y = np.load(f, allow_pickle=False), np.load(p, allow_pickle=False)
        if x.shape != (len(y), 768) or not np.isfinite(x).all(): raise ValueError('Invalid data')
        return torch.as_tensor(x, device=device), y

    x, y = load(train_tag); fit_ids, cal_ids = calibration_rows(y)
    r['fit_rows'], r['calibration_rows'] = len(fit_ids), len(cal_ids)
    np.savez_compressed(a.output / 'partitions.npz', fit=fit_ids, calibration=cal_ids)
    r['partition_sha256'] = digest(a.output / 'partitions.npz')
    mean, std = x[fit_ids].mean(0), x[fit_ids].std(0, unbiased=False).clamp_min(1e-6)
    x = (x - mean) / std; center = x[fit_ids].mean(0); x -= center
    fit_x, cal_x = x[fit_ids], x[cal_ids]
    fit_y = torch.as_tensor(y[fit_ids], device=device); cal_y = y[cal_ids]
    classes = len(np.unique(y)); candidates = {}
    reference_heads = heads(fit_x, fit_y, classes, a.seed)
    cal_reference = evaluate(cal_x, cal_y, reference_heads)
    r['reference_calibration'] = cal_reference.mean(1).tolist(); save()
    for bits in (32, 64, 128):
        basis = itq_basis(fit_x, bits, a.seed)
        for method in a.methods:
            model = None if method == 'itq' else train_code(fit_x, fit_y, basis, method, a.seed, 60)
            tr, train_wire = message(fit_x, basis, model)
            ca, cal_wire = message(cal_x, basis, model)
            fitted = heads(tr, fit_y, classes, a.seed)
            scores = evaluate(ca, cal_y, fitted)
            key = f'{method}-{bits}'
            r['rows'][key] = {'calibration': scores.mean(1).tolist(),
                              'calibration_bound': bound(cal_reference, scores), 'bits': bits}
            torch.save({'model': None if model is None else model.state_dict(),
                        'basis': basis, 'mean': mean, 'std': std, 'center': center,
                        'heads': {k: m.state_dict() for k, m in fitted[0].items()},
                        'head_mean': fitted[1], 'head_scale': fitted[2]}, a.output / f'{key}.pt')
            np.savez_compressed(a.output / f'{key}_calibration.npz', scores=scores,
                                labels=cal_y, train_wire=train_wire, calibration_wire=cal_wire)
            candidates[key] = (basis, model, fitted)
            save(); print('CALIBRATION', key, r['rows'][key], flush=True)
    for method in a.methods:
        valid = [bits for bits in (32, 64, 128)
                 if r['rows'][f'{method}-{bits}']['calibration_bound']['upper95'] <= .01]
        r['selected'][method] = min(valid) if valid else None
    r['selection_locked'] = True; r['selection_locked_unix'] = time.time(); save()
    # Official evaluation labels are opened only after all choices are locked.
    test, test_y = load(test_tag); test = (test - mean) / std - center
    reference = evaluate(test, test_y, reference_heads)
    r['reference_test'] = reference.mean(1).tolist()
    for key, (basis, model, fitted) in candidates.items():
        test_code, wire = message(test, basis, model); scores = evaluate(test_code, test_y, fitted)
        r['rows'][key]['test'] = scores.mean(1).tolist()
        r['rows'][key]['test_bound'] = bound(reference, scores)
        np.savez_compressed(a.output / f'{key}_test.npz', scores=scores,
                            labels=test_y, wire=wire, reference=reference)
        r['rows'][key]['test_sha256'] = digest(a.output / f'{key}_test.npz')
        save(); print('TEST', key, r['rows'][key], flush=True)
    r['complete'] = True; r['elapsed_seconds'] = time.time() - r['start_unix']; save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'output'): p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--dataset', choices=['ImageNet-100', 'CIFAR-100'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--methods', nargs='+', choices=['itq', 'csq', 'cosine', 'llc'],
                   default=['itq', 'csq', 'cosine', 'llc'])
    run(p.parse_args())
