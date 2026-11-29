"""Remote-only, preregistered held-out-class controls for the SSC revision.

LLC implements the two published learning stages on the same frozen features;
it is a frozen-feature adaptation, not an evaluation of the authors' ResNet.
All arrays, predictions, wires and checkpoints remain in the remote run folder.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ssc_residual_transfer import binary, digest, receiver
from ssc_receiver_replay import paired, retrieval
from ssc_target_metric_replay import fit as fit_search


class Projection(nn.Module):
    def __init__(self, dim, bits, width=1024):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Linear(width, bits))

    def forward(self, x):
        return self.net(x)


def ste(x):
    return binary(x).detach() + x - x.detach()


def fit_llc(x, y, classes, bits, seed, epochs, model=None):
    """LLC: binary class-code CE, followed by fixed-codebook instance BCE."""
    torch.manual_seed(seed)
    model = (Projection(x.shape[1], bits) if model is None else model).to(x.device)
    codebook = nn.Parameter(torch.randn(classes, bits, device=x.device) * .01)
    opt = torch.optim.AdamW([*model.parameters(), codebook], lr=.003, weight_decay=.0001)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    for phase in (1, 2):
        if phase == 2:
            target = binary(codebook.detach())
            opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
        for epoch in range(epochs):
            for ids in torch.randperm(len(y), device=x.device, generator=rng).split(4096):
                z = model(x[ids])
                loss = (F.cross_entropy(z @ ste(codebook).T, y[ids]) if phase == 1 else
                        F.binary_cross_entropy_with_logits(z, (target[y[ids]] + 1) / 2))
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite LLC loss')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if epoch in (0, epochs - 1):
                print('LLC', seed, phase, epoch + 1, float(loss.detach()), flush=True)
    return model.eval(), target


def fit_independent(x, y, classes, seed, epochs):
    """Train 64 supervised bits alone; concatenate a frozen 64-bit sketch later."""
    torch.manual_seed(seed)
    model = Projection(x.shape[1], 64).to(x.device)
    heads = nn.ModuleList([nn.Linear(64, classes), nn.Sequential(
        nn.Linear(64, 256), nn.GELU(), nn.Linear(256, classes))]).to(x.device)
    proto = nn.Parameter(torch.randn(classes, 64, device=x.device) * .01)
    opt = torch.optim.AdamW([*model.parameters(), *heads.parameters(), proto],
                           lr=.003, weight_decay=.0001)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(y), device=x.device, generator=rng).split(4096):
            z = model(x[ids]); q = ste(z)
            cos = 16 * F.linear(F.normalize(q), F.normalize(proto))
            loss = (sum(F.cross_entropy(h(q), y[ids]) for h in heads)
                    + F.cross_entropy(cos, y[ids])) / 3
            c = z - z.mean(0); cov = c.T @ c / len(c)
            loss += .1 * z.mean(0).square().mean()
            loss += (cov - torch.diag_embed(cov.diag())).square().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model.eval()


def fit_posterior(x, y, classes, seed, epochs):
    torch.manual_seed(seed)
    model = nn.Linear(x.shape[1], classes).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(epochs):
        for ids in torch.randperm(len(y), device=x.device, generator=rng).split(4096):
            loss = F.cross_entropy(model(x[ids]), y[ids])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return model.eval()


def pack_posterior(probabilities):
    """Eight entries, each a seven-bit class index and a nine-bit probability."""
    if probabilities.ndim != 2 or not 8 <= probabilities.shape[1] <= 128:
        raise ValueError('Posterior must have 8..128 source classes')
    ids = np.argsort(-probabilities, axis=1, kind='stable')[:, :8]
    val = np.rint(np.take_along_axis(probabilities, ids, 1) * 511).astype('uint16')
    words = (ids.astype('uint16') << 9) | val
    wire = np.stack((words >> 8, words & 255), axis=2).astype('uint8').reshape(-1, 16)
    return wire


def unpack_posterior(wire, classes):
    if wire.dtype != np.uint8 or wire.ndim != 2 or wire.shape[1] != 16:
        raise ValueError('Invalid posterior wire')
    words = wire.reshape(-1, 8, 2).astype('uint16')
    words = (words[:, :, 0] << 8) | words[:, :, 1]
    ids = (words >> 9).astype('int64'); val = (words & 511).astype('f4') / 511
    if np.any(ids >= classes) or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError('Invalid or duplicate class index')
    decoded = np.zeros((len(wire), classes), dtype='f4')
    np.put_along_axis(decoded, ids, val, axis=1)
    return decoded


@torch.no_grad()
def encode(model, x, method, basis, classes):
    pieces = []
    for batch in x.split(8192):
        z = model(batch)
        if method == 'posterior':
            pieces.append(z.softmax(1).cpu().numpy())
        else:
            q = binary(z)
            if method == 'independent':
                q = torch.cat((binary(batch @ basis[:, :64]), q), 1)
            pieces.append(q.cpu().numpy())
    values = np.concatenate(pieces)
    if method == 'posterior':
        wire = pack_posterior(values); decoded = unpack_posterior(wire, classes)
    else:
        if values.shape[1] != 128 or not np.isin(values, [-1, 1]).all():
            raise ValueError('Invalid sign code')
        wire = np.packbits(values > 0, axis=1, bitorder='big')
        decoded = np.unpackbits(wire, axis=1, bitorder='big').astype('f4') * 2 - 1
        if not np.array_equal(values, decoded):
            raise ValueError('Packing changed a sign')
    if wire.shape != (len(x), 16):
        raise ValueError('Every message must be exactly 128 bits')
    return torch.as_tensor(decoded, device=x.device), wire


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    d = torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(.25)
    a.output.mkdir(exist_ok=False)
    r = dict(complete=False, seed=a.seed, epochs_per_stage=a.epochs,
             llc_stages=2, receiver_steps=1000, bits=128, rows={},
             runner_sha256=digest(Path(__file__)), input_hashes={},
             start_unix=time.time(), torch=torch.__version__)

    def save():
        tmp = a.output / 'result.partial'
        tmp.write_text(json.dumps(r, indent=2) + '\n'); tmp.replace(a.output / 'result.json')

    def load(tag):
        f, y = [a.data / f'{prefix}_{tag}.npy' for prefix in ('F', 'y')]
        r['input_hashes'][tag] = [digest(f), digest(y)]
        x, y = np.load(f, allow_pickle=False), np.load(y, allow_pickle=False)
        if x.shape != (len(y), 768) or y.ndim != 1 or not np.isfinite(x).all():
            raise ValueError('Invalid frozen features')
        return torch.as_tensor(x, device=d), y

    old = a.archive / 'replay/fixed' / f'unseen-{a.seed}'
    report = json.loads((old / 'result.json').read_text())
    if not report['complete'] or report['seed'] != a.seed:
        raise ValueError('Incomplete reference run')
    source, target = report['train_class_ids'], report['test_class_ids']
    if len(source) != 80 or len(target) != 20 or set(source) & set(target):
        raise ValueError('Wrong class split')
    r['source_class_ids'], r['target_class_ids'] = source, target
    x, y = load('train'); v, vy = load('val')
    if any(r['input_hashes'][tag] != report['input_hashes'][tag] for tag in ('train', 'val')):
        raise ValueError('Frozen feature or label hash changed')
    sm, tm, vm = np.isin(y, source), np.isin(y, target), np.isin(vy, target)
    ck = torch.load(old / 'itq.pt', weights_only=True, map_location=d)
    if not torch.allclose(x[sm].mean(0), ck['mean'], atol=1e-6, rtol=0):
        raise ValueError('Source normalization mismatch')
    x = (x - ck['mean']) / ck['std']; v = (v[vm] - ck['mean']) / ck['std']
    center = ck['encoder']['center']; basis = ck['encoder']['rotated']
    x -= center; v -= center
    sy = torch.as_tensor(np.searchsorted(source, y[sm]), device=d)
    ty = torch.as_tensor(np.searchsorted(target, y[tm]), device=d)
    ev = np.searchsorted(target, vy[vm])
    sx, tx = x[sm], x[tm]
    with np.load(old / 'itq.npz', allow_pickle=False) as raw:
        if digest(old / 'itq.npz') != report['rows']['itq']['sha256']:
            raise ValueError('Reference wire hash changed')
        for features, key in [(tx, 'train_wire'), (v, 'eval_wire')]:
            # Match the archived projection batch shape as well as its weights.
            # A different GEMM shape can change signs extremely close to zero.
            signs = torch.cat([binary(batch @ basis) for batch in features.split(8192)])
            actual = np.packbits(signs.cpu().numpy() > 0, axis=1)
            if not np.array_equal(actual, raw[key]):
                raise ValueError('ITQ wire gate failed')
        direct_itq, _ = retrieval(torch.as_tensor(
            np.unpackbits(raw['eval_wire'], axis=1).astype('f4') * 2 - 1, device=d), vy[vm])
        if abs(direct_itq.mean() - report['rows']['itq']['map']) > 1e-6:
            raise ValueError('Reference retrieval mismatch')
    metric_dir = a.archive / 'target_metric' / f'seed-{a.seed}'
    metric_record = json.loads((metric_dir / 'result.json').read_text())
    if not metric_record['complete'] or metric_record['seed'] != a.seed:
        raise ValueError('Invalid target search reference')
    metric_file = metric_dir / 'itq.npz'
    if digest(metric_file) != metric_record['rows']['itq']['sha256']:
        raise ValueError('Target search reference hash changed')
    with np.load(metric_file, allow_pickle=False) as raw:
        if not np.array_equal(raw['y'], vy[vm]):
            raise ValueError('Target query order mismatch')
        reference = {'direct': direct_itq, 'linear_search': raw['linear'], 'neural_search': raw['mlp']}
    r['reference_report_sha256'] = digest(old / 'result.json')
    r['reference_target_sha256'] = digest(metric_dir / 'result.json')
    r['wire_gate'] = True
    save()
    for method in a.methods:
        start = time.time()
        if method == 'llc':
            model, codebook = fit_llc(sx, sy, 80, 128, a.seed, a.epochs)
        elif method == 'independent':
            model = fit_independent(sx, sy, 80, a.seed, a.epochs)
            codebook = None
        else:
            model = fit_posterior(sx, sy, 80, a.seed, a.epochs)
            codebook = None
        train, tw = encode(model, tx, method, basis, 80)
        test, vw = encode(model, v, method, basis, 80)
        pred = {kind: receiver(train, ty, test, 20, a.seed, 1000, kind)
                for kind in ('linear', 'mlp')}
        ap, recall = retrieval(test, vy[vm])
        scores = {'direct': ap}
        for kind, label in [('linear', 'linear_search'), ('mlp', 'neural_search')]:
            emb = fit_search(train, ty, test, 20, a.seed, kind)
            scores[label], _ = retrieval(emb, vy[vm])
        artifact = a.output / f'{method}.npz'
        np.savez_compressed(artifact, labels=vy[vm], train_wire=tw, eval_wire=vw,
                            recall=recall, **pred, **scores)
        torch.save({'model': model.state_dict(), 'codebook': codebook,
                    'source_classes': source, 'mean': ck['mean'], 'std': ck['std'],
                    'center': center, 'basis': basis}, a.output / f'{method}.pt')
        r['rows'][method] = dict(linear=float((pred['linear'] == ev).mean()),
                                mlp=float((pred['mlp'] == ev).mean()),
                                **{key: float(value.mean()) for key, value in scores.items()},
                                paired_vs_itq={key: paired(value, reference[key]) for key, value in scores.items()},
                                artifact_sha256=digest(artifact), elapsed_seconds=time.time() - start)
        save(); print('RESULT', method, r['rows'][method], flush=True)
    r['complete'] = True; r['elapsed_seconds'] = time.time() - r['start_unix']; save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'archive', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seed', type=int, choices=[0, 1, 2], required=True)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--methods', nargs='+', choices=['llc', 'posterior', 'independent'],
                   default=['llc', 'posterior', 'independent'])
    run(p.parse_args())
