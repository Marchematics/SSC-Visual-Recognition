"""Train equal-budget binary encoders with source labels or source feature neighborhoods."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ssc_residual_transfer import binary, digest, fit_itq, message, receiver, SPLITS
from ssc_receiver_replay import paired, retrieval


def _hadamard(n):
    """Sylvester Hadamard matrix of order n (n power of 2)."""
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def csq_centers(nclass, k, seed=0):
    """CSQ hash centers: rows/cols of a Hadamard matrix, balanced per bit (Hadamard + Bernoulli, CSQ CVPR'20)."""
    n = 1
    while n < max(nclass, k):
        n *= 2
    H = _hadamard(n)
    C = H[:nclass, :k].copy()
    # balance each bit (~half +1 / half -1) by flipping the majority side
    rng = np.random.RandomState(seed)
    for j in range(k):
        pos = np.where(C[:, j] > 0)[0]
        if len(pos) > nclass // 2:
            flip = rng.permutation(pos)[:len(pos) - nclass // 2]
            C[flip, j] = -1.0
        elif len(pos) < nclass // 2:
            neg = np.where(C[:, j] <= 0)[0]
            flip = rng.permutation(neg)[:(nclass // 2) - len(pos)]
            C[flip, j] = 1.0
    # de-duplicate centres with tiny Bernoulli perturbations
    seen = set(); out = []
    for i in range(nclass):
        r = tuple(C[i])
        while r in seen:
            j = rng.randint(0, k); C[i, j] *= -1; r = tuple(C[i])
        seen.add(r); out.append(C[i])
    return np.stack(out).astype(np.float32)


class Code(nn.Module):
    def __init__(self, basis):
        super().__init__()
        self.register_buffer('basis', basis)
        self.proj = nn.Sequential(nn.Linear(768, 2048), nn.GELU(), nn.Linear(2048, 128))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def continuous(self, x):
        return x @ self.basis + .15 * self.proj(x)

    def forward(self, x):
        z = self.continuous(x)
        return binary(z) + (z - z.detach()), z


def train(x, y, basis, nclass, method, seed, epochs):
    torch.manual_seed(seed)
    model = Code(basis).to(x.device)
    heads = nn.ModuleList([nn.Linear(128, nclass),
                           nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, nclass))]).to(x.device)
    proto = nn.Parameter(torch.randn(nclass, 128, device=x.device) * .01)
    opt = torch.optim.AdamW([*model.parameters(), *heads.parameters(), proto], lr=.002, weight_decay=.0001)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    centers = torch.as_tensor(csq_centers(nclass, 128, seed), device=x.device) if method == 'csq' else None
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=rng, device=x.device).split(2048):
            f, l = x[idx], y[idx]
            b, z = model(f)
            read = z if method == 'continuous' else b
            cos = 10 * F.linear(F.normalize(read), F.normalize(proto))
            risks = torch.stack([F.cross_entropy(h(read), l) for h in heads] + [F.cross_entropy(cos, l)])
            if method == 'cosine':
                loss = risks[2]
            elif method == 'csq':
                soft = z.tanh()
                k = len(l) // 2
                loss = F.binary_cross_entropy((soft + 1) / 2, (centers[l] + 1) / 2)
                if k:
                    logits = (10 / 128) * (soft[:k] @ soft[k:].T)
                    loss = loss + .1 * F.binary_cross_entropy_with_logits(logits, (l[:k, None] == l[k:]).float())
                loss = loss + .01 * (soft.abs() - 1).square().mean()
            elif method == 'balanced':
                # Give the worst-performing receiver the most weight while
                # keeping all receivers in the objective.
                loss = torch.logsumexp(3 * risks, 0) / 3
                n = min(len(l), 512)
                if n > 1:
                    q = F.normalize(b[:n]); logits = (q @ q.T) / .1
                    diag = torch.eye(n, device=x.device, dtype=torch.bool)
                    pos = (l[:n, None] == l[None, :n]) & ~diag
                    valid = pos.any(1)
                    if valid.any():
                        lp = logits - logits.masked_fill(diag, -torch.inf).logsumexp(1, keepdim=True)
                        loss = loss - .25 * ((lp * pos).sum(1)[valid] / pos.sum(1)[valid]).mean()
            else:
                loss = risks.mean()
            if method in ('geometry', 'semi'):
                n = min(len(f) // 2, 256)
                if n:
                    x1, x2 = F.normalize(f[:n]), F.normalize(f[n:2*n])
                    b1, b2 = F.normalize(b[:n]), F.normalize(b[n:2*n])
                    targets = (24 * x1 @ x2.T).softmax(1)
                    d = F.kl_div((24 * b1 @ b2.T).log_softmax(1), targets, reduction='batchmean')
                    loss = d if method == 'geometry' else loss + 2. * d
                margins = f @ basis
                loss = loss + .25 * F.mse_loss(z, margins)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    dev = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    r = dict(complete=False, dataset=a.dataset, seed=a.seed, mode=a.mode, split_seed=a.split_seed, epochs=a.epochs,
             steps=a.steps,bits=128, rows={}, input_hashes={}, torch=torch.__version__, runner_sha256=digest(Path(__file__)))

    def save():
        p = a.output / 'result.partial'
        p.write_text(json.dumps(r, indent=2) + '\n')
        p.replace(a.output / 'result.json')

    def load(name):
        fp, yp = [a.data / f'{prefix}_{name}.npy' for prefix in ('F', 'y')]
        f, y = [np.load(p, allow_pickle=False) for p in (fp, yp)]
        if f.shape != (len(y), 768) or y.ndim != 1 or not np.isfinite(f).all():
            raise ValueError('Invalid input feature data')
        r['input_hashes'][name] = [digest(fp), digest(yp)]
        return f.astype('f4', copy=False), y.astype('i8', copy=False)

    fit, test = SPLITS[a.dataset]
    x, y = load(fit)
    classes = np.unique(y)
    source = np.sort(np.random.default_rng(a.split_seed).permutation(classes)[:60]) if a.mode != 'seen' else classes
    eval_classes = classes
    if a.mode != 'seen':
        other = np.random.default_rng(a.split_seed).permutation(classes)[60:]
        eval_classes = np.sort(other[:20] if a.mode == 'dev' else other[20:])
    use = np.isin(y, source)
    fit_head = np.isin(y, eval_classes)
    if a.mode == 'dev':
        from ssc_residual_transfer import stratified_dev
        valid = stratified_dev(y, a.split_seed) & fit_head
        fit_head &= ~valid
        t, ty = x[valid], y[valid]
    else:
        t, ty = load(test)
        valid = np.isin(ty, eval_classes)
        t, ty = t[valid], ty[valid]
    if not np.array_equal(np.unique(y[fit_head]), eval_classes) or not np.array_equal(np.unique(ty), eval_classes):
        raise ValueError('Missing held-out class')
    r['source_classes'], r['eval_classes'] = source.tolist(), eval_classes.tolist()
    sx = torch.as_tensor(x[use], device=dev)
    mu, sd = sx.mean(0), sx.std(0, unbiased=False).clamp_min(1e-6)
    sx = (sx - mu) / sd
    center, _, basis = fit_itq(sx, a.seed)
    sx -= center
    hx, tx = [(torch.as_tensor(z, device=dev) - mu) / sd - center for z in (x[fit_head], t)]
    sy = torch.as_tensor(np.searchsorted(source, y[use]), device=dev)
    py = torch.as_tensor(np.searchsorted(eval_classes, y[fit_head]), device=dev)
    ey = np.searchsorted(eval_classes, ty)
    for m in ('clean', *a.methods):
        if m == 'clean':
            h, v, w = hx, tx, {}
        else:
            model = Code(basis).to(dev).eval() if m == 'itq' else train(sx, sy, basis, len(source), m, a.seed, a.epochs)
            if m == 'continuous':
                with torch.inference_mode():
                    h = torch.cat([model.continuous(j) for j in hx.split(8192)])
                    v = torch.cat([model.continuous(j) for j in tx.split(8192)])
                w = {}
            else:
                h, train_wire = message(model, hx)
                v, test_wire = message(model, tx)
                w = dict(train_wire=train_wire, eval_wire=test_wire)
            torch.save(dict(model=model.state_dict(), mean=mu, std=sd, center=center), a.output / f'{m}.pt')
        predictions = {k: receiver(h, py, v, len(eval_classes), a.seed, a.steps, k) for k in ('linear','mlp')}
        ap, recall = retrieval(v, ty)
        if m == 'clean':
            clean_ap = ap
        p = a.output / f'{m}.npz'
        np.savez_compressed(p, labels=ty, receiver_labels=ey, ap=ap, recall=recall, **predictions, **w)
        r['rows'][m] = dict(linear=float((predictions['linear'] == ey).mean()), mlp=float((predictions['mlp'] == ey).mean()),
                            map=float(ap.mean()), recall=recall.mean(0).tolist(), paired_ci=paired(ap, clean_ap), sha256=digest(p))
        print(m,r['rows'][m],flush=True)
        save()
    r['complete'] = True
    save()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--mode', required=True, choices=['seen','dev','unseen'])
    p.add_argument('--dataset', required=True, choices=['ImageNet-100','CIFAR-100'])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split-seed', type=int, default=67241)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--methods', nargs='+', default=['itq','cosine','committee','geometry','semi'],
                   choices=['itq','cosine','committee','geometry','semi','continuous','csq','balanced'])
    a = p.parse_args()
    if min(a.steps,a.epochs) < 1 or len(a.methods) != len(set(a.methods)):
        p.error('Positive budgets and unique methods required')
    run(a)
