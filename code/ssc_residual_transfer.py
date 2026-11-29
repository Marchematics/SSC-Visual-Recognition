"""Compare 128-bit frozen encoders under equal receiver budgets on joysuch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BITS = 128
SPLITS = {'ImageNet-100': ('train', 'val'), 'CIFAR-100': ('cifar_train', 'cifar_test'),
          'Flowers-102': ('flowers_train', 'flowers_test'), 'AwA2': ('awa2_train', 'awa2_test')}
METHODS = ('itq', 'supervised', 'split', 'residual', 'split16', 'split32')


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def stratified_dev(y, seed):
    rng = np.random.default_rng(seed)
    dev = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        rows = np.flatnonzero(y == label)
        dev[rng.permutation(rows)[:max(1, len(rows) // 5)]] = True
    if not np.array_equal(np.unique(y[~dev]), np.unique(y)):
        raise ValueError('Each class must have separate fitting and validation data')
    return dev


def binary(x):
    return torch.where(x >= 0, 1.0, -1.0)


def fit_itq(x, seed):
    # All source fitting rows contribute, regardless of shard ordering.
    center = x.mean(0)
    centered = x - center
    _, vectors = torch.linalg.eigh(centered.T @ centered / len(x))
    pca = vectors[:, -BITS:].flip(1).contiguous()
    z = centered @ pca
    g = torch.Generator(device=x.device).manual_seed(seed)
    rotation, _ = torch.linalg.qr(torch.randn((BITS, BITS), device=x.device, generator=g))
    for _ in range(30):
        u, _, vh = torch.linalg.svd(z.T @ binary(z @ rotation), full_matrices=False)
        rotation = u @ vh
    return center, pca, pca @ rotation


class Encoder(nn.Module):
    def __init__(self, dim, method, state):
        super().__init__()
        center, pca, rotated = state
        self.method = method
        self.learned_bits = {'supervised': BITS, 'split16': 16, 'split32': 32}.get(method, BITS // 2)
        self.register_buffer('center', center)
        self.register_buffer('pca', pca)
        self.register_buffer('rotated', rotated)
        if method != 'itq':
            self.project = nn.Sequential(nn.Linear(dim, 1024), nn.GELU(),
                                         nn.Linear(1024, self.learned_bits))
        if method == 'residual':
            self.reconstruct = nn.Linear(BITS, BITS)

    def forward(self, features):
        x = features - self.center
        if self.method == 'itq':
            return binary(x @ self.rotated), None
        z = self.project(x)
        learned = binary(z) + (z - z.detach())
        if self.method == 'supervised':
            return learned, z
        generic = binary(x @ self.rotated[:, :BITS - self.learned_bits])
        return torch.cat((generic, learned), dim=1), z


def train_encoder(x, y, method, state, seed, epochs, nclass=100):
    torch.manual_seed(seed)
    encoder = Encoder(x.shape[1], method, state).to(x.device)
    if method == 'itq':
        return encoder.eval()
    linear = nn.Linear(BITS, nclass).to(x.device)
    mlp = nn.Sequential(nn.Linear(BITS, 256), nn.GELU(), nn.Linear(256, nclass)).to(x.device)
    proto = nn.Linear(BITS, nclass, bias=False).to(x.device)
    opt = torch.optim.AdamW([*encoder.parameters(), *linear.parameters(), *mlp.parameters(),
                             *proto.parameters()], lr=.003, weight_decay=.0001)
    target_scale = ((x - state[0]) @ state[1]).square().mean().clamp_min(1e-6)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), device=x.device).split(4096):
            opt.zero_grad(set_to_none=True)
            b, z = encoder(x[idx])
            cosine = 16 * F.linear(F.normalize(b), F.normalize(proto.weight))
            loss = (F.cross_entropy(linear(b), y[idx]) + F.cross_entropy(mlp(b), y[idx])
                    + F.cross_entropy(cosine, y[idx])) / 3
            c = z - z.mean(0)
            cov = c.T @ c / len(c)
            loss = loss + .1 * z.mean(0).square().mean()
            loss = loss + (cov - torch.diag_embed(cov.diag())).square().mean()
            if method == 'residual':
                # The fixed bits preserve a generic sketch. Train the remaining bits
                # to predict feature information still missing from the whole message.
                target = (x[idx] - state[0]) @ state[1]
                loss = loss + F.mse_loss(encoder.reconstruct(b), target) / target_scale
            loss.backward()
            opt.step()
    return encoder.eval()


@torch.no_grad()
def message(encoder, x):
    signs = torch.cat([encoder(batch)[0] for batch in x.split(8192)]).cpu().numpy()
    if signs.shape != (len(x), BITS) or not np.all((signs == -1) | (signs == 1)):
        raise ValueError('Invalid binary output')
    wire = np.packbits(signs > 0, axis=1, bitorder='big')
    decoded = 2 * np.unpackbits(wire, axis=1, bitorder='big').astype('f4') - 1
    if not np.array_equal(decoded, signs):
        raise ValueError('Wire does not reproduce encoder signs')
    return torch.from_numpy(decoded).to(x.device), wire


def receiver(train, y, test, nclass, seed, steps, kind, center_from=None):
    torch.manual_seed(seed)
    mean = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-6)
    if center_from is not None:
        scale[center_from:] = 1
    train, test = (train - mean) / scale, (test - mean) / scale
    model = nn.Linear(train.shape[1], nclass) if kind == 'linear' else nn.Sequential(
        nn.Linear(train.shape[1], 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, nclass))
    model = model.to(train.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    rng = torch.Generator(device=train.device).manual_seed(seed + 999)
    count = 0
    while count < steps:
        for idx in torch.randperm(len(y), device=y.device, generator=rng).split(4096):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(train[idx]), y[idx]).backward()
            opt.step()
            count += 1
            if count == steps:
                break
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x).argmax(1) for x in test.split(8192)]).cpu().numpy()


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda:0')
    args.output.mkdir(exist_ok=False)
    report = {'complete': False, 'phase': args.phase, 'seed': args.seed,
              'epochs': args.epochs, 'steps': args.steps, 'bits': BITS, 'rows': [],
              'torch': torch.__version__, 'runner_sha256': digest(Path(__file__)), 'splits': {}}

    def save():
        p = args.output / 'result.partial'
        p.write_text(json.dumps(report, indent=2) + '\n')
        p.replace(args.output / 'result.json')

    def tensor(a):
        return torch.as_tensor(a, device=device)

    def load(suffix):
        fp, yp = (args.data / f'{prefix}_{suffix}.npy' for prefix in ('F', 'y'))
        x = np.load(fp, allow_pickle=False).astype('f4', copy=False)
        y = np.load(yp, allow_pickle=False).astype('int64', copy=False)
        if x.shape != (len(y), 768) or y.ndim != 1 or not np.isfinite(x).all():
            raise ValueError(f'Invalid feature or label arrays for {suffix}')
        return x, y, [digest(fp), digest(yp)]

    src, src_y, src_digest = load('train')
    src_fit = ~stratified_dev(src_y, 5413) if args.phase == 'dev' else slice(None)
    sx = tensor(src[src_fit])
    mean, scale = sx.mean(0), sx.std(0, unbiased=False).clamp_min(1e-6)
    sx = (sx - mean) / scale
    state = fit_itq(sx, args.seed)
    encoders = {}
    for method in args.methods:
        encoders[method] = train_encoder(sx, tensor(src_y[src_fit]), method, state, args.seed, args.epochs)
        torch.save({'encoder': encoders[method].state_dict(), 'mean': mean, 'scale': scale},
                   args.output / f'{method}.pt')
        print('ENCODER', method, flush=True)
    del sx

    for name, (fit_name, eval_name) in SPLITS.items():
        x, y, train_sha = (src, src_y, src_digest) if fit_name == 'train' else load(fit_name)
        if args.phase == 'dev':
            mask = stratified_dev(y, 5413)
            ev, ey, eval_sha = x[mask], y[mask], train_sha
            x, y = x[~mask], y[~mask]
        else:
            ev, ey, eval_sha = load(eval_name)
            mask = np.array([], dtype=bool)
        if not np.array_equal(np.unique(y), np.arange(y.max() + 1)) or not np.isin(ey, y).all():
            raise ValueError(f'Mismatched label space for {name}')
        report['splits'][name] = {'fit_rows': len(y), 'eval_rows': len(ey), 'train_sha256': train_sha,
                                  'eval_sha256': eval_sha, 'dev_mask_sha256': hashlib.sha256(mask).hexdigest()}
        tx, vx = (tensor(t) - mean for t in (x, ev))
        tx, vx = tx / scale, vx / scale
        for method in ('clean', *args.methods):
            if method == 'clean':
                a, b, wires = tx, vx, ()
            else:
                a, wt = message(encoders[method], tx)
                b, we = message(encoders[method], vx)
                wires = wt, we
            nclass = int(y.max()) + 1
            scores, predictions = {}, {}
            for kind in args.receivers:
                pred = receiver(a, tensor(y), b, nclass, args.seed, args.steps, kind)
                scores[kind] = float((pred == ey).mean())
                predictions[kind] = pred
            extra = {}
            if args.retrieval:
                from ssc_receiver_replay import retrieval
                ap, recall = retrieval(b, ey)
                extra = dict(ap=ap, recall=recall)
            out = args.output / f'{name}_{method}.npz'
            np.savez_compressed(out, labels=ey, **predictions, **extra,
                                **(dict(train_wire=wires[0], eval_wire=wires[1]) if wires else {}))
            row = {'dataset': name, 'method': method, 'scores': scores, 'artifact_sha256': digest(out)}
            if extra:
                row.update(map=float(ap.mean()), recall=recall.mean(0).tolist())
            report['rows'].append(row)
            save()
            print(row, flush=True)
    report['complete'] = True
    save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['dev', 'test'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS[:4])
    p.add_argument('--retrieval', action='store_true')
    p.add_argument('--receivers', nargs='+', choices=['linear', 'mlp'], default=['linear', 'mlp'])
    a = p.parse_args()
    if a.epochs < 1 or a.steps < 1 or len(set(a.methods)) != len(a.methods):
        p.error('Positive training budgets and unique method names are required')
    run(a)
