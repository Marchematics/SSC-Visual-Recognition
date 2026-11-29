"""SSC structural improvement experiments (task-4 / method-improve).

Same data + split + probes as `ssc_family_train.py` (baseline 64b linear=0.920), but the
encoder (projection / binarizer / family loss) is configurable.  One file, registry of
variants, incremental JSON output.

Usage (remote):
  OMP_NUM_THREADS=12 nice -n 10 python ssc_struct_train.py --variants base,h512 --k 64 \
      --seeds 0,1,2 --splits 0 --out results/icm/ssc_struct_screen1.json
  ... --cvfolds 5        # full-5000 5-fold CV evaluation instead of the canonical 1k test
  ... --set hidden=512   # override one knob for a quick sweep (name gets suffix)
"""
import os, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

D = os.environ.get("SSC_DATA_DIR", "data/icm/ssc")
RES = os.environ.get("SSC_RESULTS_DIR", "results/icm")
P5 = ["linear", "mlp", "cosine", "knn", "map10"]


# ----------------------------------------------------------------------------- encoder
class Hash(torch.nn.Module):
    """d -> [hidden blocks] -> k, sign binarizer with learned bias, configurable STE."""

    def __init__(self, d, k, hidden=256, depth=2, ln=False, residual=False, ste="hard", alpha=1.0):
        super().__init__()
        self.depth, self.ste, self.alpha = depth, ste, alpha
        self.residual, self.use_ln = residual, ln
        self.layers = torch.nn.ModuleList([torch.nn.Linear(d, hidden)])
        for _ in range(max(depth - 2, 0)):
            self.layers.append(torch.nn.Linear(hidden, hidden))
        self.norms = torch.nn.ModuleList([torch.nn.LayerNorm(hidden) for _ in range(max(depth - 2, 0))])
        self.fout = torch.nn.Linear(hidden, k)
        torch.nn.init.normal_(self.fout.weight, std=1.0 / np.sqrt(hidden))
        torch.nn.init.zeros_(self.fout.bias)
        self.b = torch.nn.Parameter(torch.zeros(k))

    def project(self, x):
        h = self.layers[0](x)
        for i, layer in enumerate(self.layers[1:]):
            inp = F.gelu(h)
            if self.use_ln:
                inp = self.norms[i](inp)
            o = layer(inp)
            h = h + o if self.residual else o
        return F.gelu(h)

    def forward(self, x, T=0.0):
        z = self.fout(self.project(x)) + self.b
        if T > 0:  # temperature-annealed differentiable surrogate (training only)
            return torch.tanh(z / T), z
        hard = torch.sign(z)
        hard = torch.where(hard == 0, torch.ones_like(hard), hard)
        return hard + self.alpha * (z - z.detach()), z


class LinHash(torch.nn.Module):
    """Pure linear 768->k binarizer (ablation: is the hidden nonlinear layer needed?)."""

    def __init__(self, d, k, hidden=0, depth=1, ln=False, residual=False, ste="hard", alpha=1.0):
        super().__init__()
        self.ste, self.alpha = ste, alpha
        self.f = torch.nn.Linear(d, k)
        torch.nn.init.normal_(self.f.weight, std=1.0 / np.sqrt(d)); torch.nn.init.zeros_(self.f.bias)
        self.b = torch.nn.Parameter(torch.zeros(k))

    def forward(self, x, T=0.0):
        z = self.f(x) + self.b
        if T > 0:
            return torch.tanh(z / T), z
        hard = torch.sign(z)
        hard = torch.where(hard == 0, torch.ones_like(hard), hard)
        return hard + self.alpha * (z - z.detach()), z


class Cos(torch.nn.Module):
    def __init__(s, d, c):
        super().__init__(); s.W = torch.nn.Parameter(torch.randn(c, d) * 0.01); s.t = 0.1

    def forward(s, x):
        return F.normalize(x, dim=1) @ F.normalize(s.W, dim=1).t() / s.t


class ProtoHead(torch.nn.Module):
    """Cosine classifier against class prototypes of the code (kNN-aware); no params."""

    def __init__(s, k, c=100, t=0.1):
        super().__init__(); s.k, s.c, s.t = k, c, t

    def forward(s, bits, y):
        P = torch.zeros(s.c, s.k, dtype=bits.dtype, device=bits.device)
        cnt = torch.zeros(s.c, dtype=bits.dtype, device=bits.device)
        P.index_add_(0, y, bits); cnt.index_add_(0, y, torch.ones_like(y, dtype=bits.dtype))
        P = P / cnt.clamp(min=1)[:, None]
        return F.normalize(bits, dim=1) @ F.normalize(P, dim=1).t() / s.t


# ----------------------------------------------------------------------------- data
def get_split(F, y, seed):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y)); ntr = int(0.8 * len(y))
    return idx[:ntr], idx[ntr:]


def preprocess(F, tr, mode="std"):
    mu = F[tr].mean(0)
    sd = F[tr].std(0) + 1e-8
    if mode == "std":
        return (F - mu) / sd
    if mode == "l2":
        Xn = (F - mu) / sd
        return Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-9)
    if mode == "whiten":  # unit-variance decorrelated coordinates (right singular dirs of train)
        C = F[tr] - mu
        _, S, Vt = np.linalg.svd(C, full_matrices=False)
        W = Vt.T * (np.sqrt(len(tr)) / (S + 1e-6))
        return (F - mu) @ W
    raise ValueError(mode)


# ----------------------------------------------------------------------------- learn
def learn_mb(Ftr, ytr, k, cfg, seed=0, teacher=None):
    """Minibatch variant of learn() (needed when n is large, e.g. the 126k train split)."""
    torch.manual_seed(seed)
    A = torch.tensor(Ftr, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.long)
    n, d = A.shape
    if cfg["linear_only"]:
        net = LinHash(d, k, ste=cfg["ste"], alpha=cfg["alpha"])
    else:
        net = Hash(d, k, hidden=cfg["hidden"], depth=cfg["depth"], ln=cfg["ln"],
                   residual=cfg["residual"], ste=cfg["ste"], alpha=cfg["alpha"])
    ncls = int(cfg.get("nclass", 100))
    heads = {"linear": torch.nn.Linear(k, ncls),
             "mlp": torch.nn.Sequential(torch.nn.Linear(k, cfg["mlp_head"]), torch.nn.GELU(),
                                        torch.nn.Linear(cfg["mlp_head"], ncls)),
             "cos": Cos(k, ncls)}
    proto = ProtoHead(k, ncls, cfg["proto_t"])
    recon = torch.nn.Linear(k, d) if cfg["recon_w"] > 0 else None
    use = [h for h in cfg["heads"] if h in heads]
    params = list(net.parameters()) + [p for h in use for p in heads[h].parameters()]
    if recon is not None:
        params += list(recon.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    E = cfg["epochs"]; warm = int(cfg["warmup"] * E)
    ema = {n_: p.detach().clone() for n_, p in net.named_parameters()} if cfg["ema"] > 0 else None

    def lr_lambda(e):
        if e < warm:
            return (e + 1) / max(warm, 1)
        if cfg["sched"] == "cos":
            return 0.5 * (1 + np.cos(np.pi * (e - warm) / max(E - warm, 1)))
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    hw = cfg["head_w"]; hwsum = max(sum(hw[h] for h in use), 1e-9)
    gen = torch.Generator().manual_seed(seed)
    bs = min(cfg["bs"], n)
    for ep in range(E):
        net.train()
        perm = torch.randperm(n, generator=gen)
        for st in range(0, n, bs):
            idx = perm[st:st + bs]
            opt.zero_grad()
            x, y1, y2, w1, w2 = A[idx], yt[idx], None, 1.0, 0.0
            if cfg["aug"] == "noise":
                x = x + cfg["aug_sigma"] * x.std() * torch.randn(x.shape, generator=gen)
            elif cfg["aug"] == "mixup":
                lam = float(np.random.RandomState(seed * 100003 + ep * 7919 + st).beta(cfg["aug_alpha"], cfg["aug_alpha"]))
                pi = torch.randperm(len(idx), generator=gen)
                x = lam * x + (1 - lam) * x[pi]
                y2, w1, w2 = y1[pi], lam, 1 - lam
            if cfg["fdrop_p"] > 0:
                mask = (torch.rand(x.shape, generator=gen) > cfg["fdrop_p"]).float() / (1 - cfg["fdrop_p"])
                x = x * mask
            if cfg["ste"] == "anneal":
                T = max(0.02, cfg["T0"] * 0.5 * (1 + np.cos(np.pi * ep / E)))
                bits, z = net(x, T=T)
            else:
                bits, z = net(x)
            loss = 0.0
            for w, tgt in ((w1, y1), (w2, y2)):
                if w <= 0 or tgt is None:
                    continue
                loss = loss + w * sum(hw[h] * F.cross_entropy(heads[h](bits), tgt, label_smoothing=cfg["ls"])
                                      for h in use) / hwsum
            if cfg["proto_w"] > 0:
                loss = loss + cfg["proto_w"] * F.cross_entropy(proto(bits, y1), y1)
            if cfg["supcon_w"] > 0:
                bn = F.normalize(bits, dim=1)
                sim = bn @ bn.t() / cfg["supcon_t"]
                m = (y1[:, None] == y1[None, :]).float(); m.fill_diagonal_(0)
                logp = F.log_softmax(sim, dim=1)
                loss = loss + cfg["supcon_w"] * (-(logp * m).sum(1) / m.sum(1).clamp(min=1)).mean()
            loss = loss + cfg["lam_bal"] * (z.mean(0) ** 2).sum() / k
            if cfg["lam_cov"] > 0:
                zc = z - z.mean(0)
                C = zc.t() @ zc / z.shape[0]
                loss = loss + cfg["lam_cov"] * ((C - torch.diag_embed(torch.diagonal(C))) ** 2).mean()
            if teacher is not None:
                wkd = cfg["kd_w"] if cfg["kd_w"] > 0 else cfg["distill_w"]
                if wkd > 0:
                    tt = cfg["kd_t"]
                    logp = F.log_softmax(heads["linear"](bits) / tt, dim=1)
                    loss = loss + wkd * tt * tt * F.kl_div(logp, teacher[idx], reduction="batchmean")
            if recon is not None:
                loss = loss + cfg["recon_w"] * F.mse_loss(recon(bits), A[idx])
            loss.backward(); opt.step()
        sched.step()
        if ema is not None:
            with torch.no_grad():
                for n_, p in net.named_parameters():
                    ema[n_].mul_(cfg["ema"]).add_(p.detach(), alpha=1 - cfg["ema"])
    if ema is not None:
        with torch.no_grad():
            for n_, p in net.named_parameters():
                p.copy_(ema[n_])
    net.heads_info = {"heads": heads, "use": use}
    return net


def learn(Ftr, ytr, k, cfg, seed=0, teacher=None):
    if cfg["bs"] > 0:
        return learn_mb(Ftr, ytr, k, cfg, seed=seed, teacher=teacher)
    torch.manual_seed(seed)
    A = torch.tensor(Ftr, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.long)
    n, d = A.shape
    if cfg["linear_only"]:
        net = LinHash(d, k, ste=cfg["ste"], alpha=cfg["alpha"])
    else:
        net = Hash(d, k, hidden=cfg["hidden"], depth=cfg["depth"], ln=cfg["ln"],
                   residual=cfg["residual"], ste=cfg["ste"], alpha=cfg["alpha"])
    ncls = int(cfg.get("nclass", 100))
    heads = {"linear": torch.nn.Linear(k, ncls),
             "mlp": torch.nn.Sequential(torch.nn.Linear(k, cfg["mlp_head"]), torch.nn.GELU(),
                                        torch.nn.Linear(cfg["mlp_head"], ncls)),
             "cos": Cos(k, ncls)}
    proto = ProtoHead(k, ncls, cfg["proto_t"])
    recon = torch.nn.Linear(k, d) if cfg["recon_w"] > 0 else None
    use = [h for h in cfg["heads"] if h in heads]
    params = list(net.parameters()) + [p for h in use for p in heads[h].parameters()]
    if recon is not None:
        params += list(recon.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    E = cfg["epochs"]; warm = int(cfg["warmup"] * E)
    ema = {n_: p.detach().clone() for n_, p in net.named_parameters()} if cfg["ema"] > 0 else None

    def lr_lambda(e):
        if e < warm:
            return (e + 1) / max(warm, 1)
        if cfg["sched"] == "cos":
            return 0.5 * (1 + np.cos(np.pi * (e - warm) / max(E - warm, 1)))
        return 1.0

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    hw = cfg["head_w"]; hwsum = max(sum(hw[h] for h in use), 1e-9)
    gen = torch.Generator().manual_seed(seed)
    for ep in range(E):
        net.train(); opt.zero_grad()
        x, y1, y2, w1, w2 = A, yt, None, 1.0, 0.0
        if cfg["aug"] == "noise":
            x = A + cfg["aug_sigma"] * A.std() * torch.randn(A.shape, generator=gen)
        elif cfg["aug"] == "mixup":
            lam = float(np.random.RandomState(seed * 100003 + ep).beta(cfg["aug_alpha"], cfg["aug_alpha"]))
            perm = torch.randperm(n, generator=gen)
            x = lam * A + (1 - lam) * A[perm]
            y2, w1, w2 = yt[perm], lam, 1 - lam
        if cfg["fdrop_p"] > 0:
            mask = (torch.rand(x.shape, generator=gen) > cfg["fdrop_p"]).float() / (1 - cfg["fdrop_p"])
            x = x * mask
        if cfg["ste"] == "anneal":
            T = max(0.02, cfg["T0"] * 0.5 * (1 + np.cos(np.pi * ep / E)))
            bits, z = net(x, T=T)
        else:
            bits, z = net(x)
        loss = 0.0
        for w, tgt in ((w1, y1), (w2, y2)):
            if w <= 0 or tgt is None:
                continue
            loss = loss + w * sum(hw[h] * F.cross_entropy(heads[h](bits), tgt, label_smoothing=cfg["ls"])
                                  for h in use) / hwsum
        if cfg["proto_w"] > 0:
            loss = loss + cfg["proto_w"] * F.cross_entropy(proto(bits, y1), y1)
        if cfg["supcon_w"] > 0:
            bn = F.normalize(bits, dim=1)
            sim = bn @ bn.t() / cfg["supcon_t"]
            m = (y1[:, None] == y1[None, :]).float(); m.fill_diagonal_(0)
            logp = F.log_softmax(sim, dim=1)
            sup = -(logp * m).sum(1) / m.sum(1).clamp(min=1)
            loss = loss + cfg["supcon_w"] * sup.mean()
        loss = loss + cfg["lam_bal"] * (z.mean(0) ** 2).sum() / k
        if cfg["lam_cov"] > 0:
            zc = z - z.mean(0)
            C = zc.t() @ zc / z.shape[0]
            loss = loss + cfg["lam_cov"] * ((C - torch.diag_embed(torch.diagonal(C))) ** 2).mean()
        if teacher is not None:
            wkd = cfg["kd_w"] if cfg["kd_w"] > 0 else cfg["distill_w"]
            if wkd > 0:
                tt = cfg["kd_t"]
                logp = F.log_softmax(heads["linear"](bits) / tt, dim=1)
                loss = loss + wkd * tt * tt * F.kl_div(logp, teacher, reduction="batchmean")
        if recon is not None:
            loss = loss + cfg["recon_w"] * F.mse_loss(recon(bits), A)
        loss.backward(); opt.step(); sched.step()
        if ema is not None:
            with torch.no_grad():
                for n_, p in net.named_parameters():
                    ema[n_].mul_(cfg["ema"]).add_(p.detach(), alpha=1 - cfg["ema"])
    if ema is not None:
        with torch.no_grad():
            for n_, p in net.named_parameters():
                p.copy_(ema[n_])
    net.heads_info = {"heads": heads, "use": use}
    return net


def codes(net, Fn):
    net.eval()
    with torch.no_grad():
        b, _ = net(torch.tensor(Fn, dtype=torch.float32))
    return b.numpy()


def codes_z(net, Fn):
    net.eval()
    with torch.no_grad():
        b, z = net(torch.tensor(Fn, dtype=torch.float32))
    return b.numpy(), z.numpy()


def itq_rotate(Z, iters=50):
    """ITQ (Gong et al. 2012): orthogonal R minimising ||sign(ZR)-ZR||; balances bits."""
    R = np.eye(Z.shape[1])
    for _ in range(iters):
        B = np.sign(Z @ R); B[B == 0] = 1
        U, S, Vt = np.linalg.svd(B.T @ Z)
        R = U @ Vt
    return R


def sign_codes(Z):
    B = np.sign(Z); B[B == 0] = 1
    return B


# ----------------------------------------------------------------------------- probes (verbatim baseline, + train diagnostic)
def probes(Btr, ytr, Bte, yte, epochs=300):
    torch.manual_seed(0)
    mu, sd = Btr.mean(0), Btr.std(0) + 1e-8
    A = torch.tensor((Btr - mu) / sd, dtype=torch.float32); T = torch.tensor((Bte - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long); out = {}
    lin = torch.nn.Linear(Btr.shape[1], 100); opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(A), yt).backward(); opt.step()
    with torch.no_grad():
        out["linear"] = float((lin(T).argmax(1).numpy() == yte).mean())
        out["linear_train"] = float((lin(A).argmax(1).numpy() == ytr).mean())
    mlp = torch.nn.Sequential(torch.nn.Linear(Btr.shape[1], 512), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(512, 100))
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(); torch.nn.functional.cross_entropy(mlp(A), yt).backward(); opt.step()
    with torch.no_grad(): out["mlp"] = float((mlp(T).argmax(1).numpy() == yte).mean())
    cos = Cos(Btr.shape[1], 100); opt = torch.optim.AdamW(cos.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(); torch.nn.functional.cross_entropy(cos(A), yt).backward(); opt.step()
    with torch.no_grad(): out["cosine"] = float((cos(T).argmax(1).numpy() == yte).mean())
    Bn = Bte / (np.linalg.norm(Bte, axis=1, keepdims=True) + 1e-9); An = Btr / (np.linalg.norm(Btr, axis=1, keepdims=True) + 1e-9)
    S = Bn @ An.T; nn = np.argsort(-S, axis=1)[:, :20]
    pred = np.array([np.bincount(ytr[v], minlength=100).argmax() for v in nn])
    out["knn"] = float((pred == yte).mean())
    rng = np.random.RandomState(0); accs = []
    for _ in range(400):
        cls = rng.choice(100, 5, replace=False); sup, qry, lab = [], [], []; ok = True
        for ci, c in enumerate(cls):
            itr = np.where(ytr == c)[0]; rng.shuffle(itr)
            ite = np.where(yte == c)[0]; rng.shuffle(ite)
            nq = min(10, len(ite))
            if len(itr) < 5 or nq < 1: ok = False; break
            sup += list(itr[:5]); qry += list(ite[:nq]); lab += [ci] * nq
        if not ok: continue
        S2 = Bn[qry] @ An[sup].T
        accs.append(float((np.repeat(np.arange(5), 5)[S2.argmax(1)] == np.array(lab)).mean()))
    out["fewshot"] = float(np.mean(accs))
    S3 = Bn @ Bn.T; np.fill_diagonal(S3, -1); top = np.argsort(-S3, axis=1)[:, :10]
    rel = (yte[top] == yte[:, None])
    ap = (np.cumsum(rel, axis=1) / np.arange(1, 11)[None, :] * rel).sum(1) / np.maximum(rel.sum(1), 1)
    out["map10"] = float(ap.mean())
    return out


def probes_cv(B_all, y_all, folds=5, epochs=300):
    """Full-5000 evaluation: 5-fold CV of every protocol on the same codes."""
    rng = np.random.RandomState(0); idx = rng.permutation(len(y_all))
    fs = np.array_split(idx, folds)
    keys = ["linear", "linear_train", "mlp", "cosine", "knn", "fewshot", "map10"]
    accs = {k: [] for k in keys}
    for f in range(folds):
        te = fs[f]; tr = np.concatenate([fs[g] for g in range(folds) if g != f])
        p = probes(B_all[tr], y_all[tr], B_all[te], y_all[te], epochs=epochs)
        for k in keys:
            accs[k].append(p[k])
    out = {k: (float(np.mean(accs[k])) if k in ("fewshot", "map10") else float(np.mean(accs[k])))
           for k in keys}
    return out


# ----------------------------------------------------------------------------- variants
def base_cfg(**kw):
    cfg = dict(hidden=256, depth=2, ln=False, residual=False, ste="hard", alpha=1.0,
               epochs=800, lr=5e-3, wd=1e-4, sched="const", warmup=0.0, lam_bal=0.1, lam_cov=0.0,
               heads=["linear", "mlp", "cos"], head_w={"linear": 1.0, "mlp": 1.0, "cos": 1.0},
               proto_w=0.0, proto_t=0.1, distill_w=0.0, aug="none", aug_sigma=0.1, aug_alpha=0.2,
               prep="std", T0=2.0, linear_only=False, ls=0.0, supcon_w=0.0, supcon_t=0.1,
               recon_w=0.0, ema=0.0, itq=False, fdrop_p=0.0, mlp_head=256,
               teacher_k=0, kd_w=0.0, kd_t=1.0, ens_n=0, teacher_epochs=0, bs=0)
    cfg.update(kw); return cfg


def hw(lin=1.0, mlp=1.0, cos=1.0):
    return {"linear": lin, "mlp": mlp, "cos": cos}


VARIANTS = {
    "base": base_cfg(),
    # ---- projection capacity / structure
    "h512": base_cfg(hidden=512),
    "h1024": base_cfg(hidden=1024),
    "d3": base_cfg(depth=3),
    "d3h512": base_cfg(depth=3, hidden=512),
    "d3lnres": base_cfg(depth=3, hidden=512, ln=True, residual=True),
    "d4lnres": base_cfg(depth=4, hidden=512, ln=True, residual=True),
    # ---- optimisation
    "e2000": base_cfg(epochs=2000),
    "e2000cos": base_cfg(epochs=2000, sched="cos", warmup=0.05),
    "e2000cos_h512": base_cfg(epochs=2000, sched="cos", warmup=0.05, hidden=512),
    "e2000cos_lr1e3": base_cfg(epochs=2000, sched="cos", warmup=0.05, lr=1e-3),
    "e2000cos_lr1e2": base_cfg(epochs=2000, sched="cos", warmup=0.05, lr=1e-2),
    "wd1e3": base_cfg(wd=1e-3),
    "wd1e2": base_cfg(wd=1e-2),
    "wd1e5": base_cfg(wd=1e-5),
    # ---- binarisation
    "ste2": base_cfg(ste="hard", alpha=2.0),
    "anneal": base_cfg(ste="anneal", T0=2.0),
    "anneal1": base_cfg(ste="anneal", T0=1.0),
    # ---- code regularisation
    "bal1": base_cfg(lam_bal=1.0),
    "bal10": base_cfg(lam_bal=10.0),
    "cov1": base_cfg(lam_cov=1.0),
    "bal1cov1": base_cfg(lam_bal=1.0, lam_cov=1.0),
    # ---- family loss
    "hf_mlp2": base_cfg(head_w=hw(mlp=2.0)),
    "hf_mlp0": base_cfg(head_w=hw(mlp=0.0)),
    "hf_cos2": base_cfg(head_w=hw(cos=2.0)),
    "proto": base_cfg(proto_w=1.0),
    "proto01": base_cfg(proto_w=0.1),
    "protonocos": base_cfg(proto_w=1.0, heads=["linear", "mlp"], head_w=hw(cos=0.0)),
    # ---- distillation from clean features
    "distill": base_cfg(distill_w=1.0),
    "distill03": base_cfg(distill_w=0.3),
    # ---- feature-space augmentation (small-data robustness)
    "noise": base_cfg(aug="noise", aug_sigma=0.1),
    "noise05": base_cfg(aug="noise", aug_sigma=0.5),
    "mixup": base_cfg(aug="mixup", aug_alpha=0.2),
    # ---- preprocessing
    "l2": base_cfg(prep="l2"),
    "whiten": base_cfg(prep="whiten"),
    # ---- v2: structure / regularisation / metric family
    "linonly": base_cfg(linear_only=True),
    "linonly_e2000": base_cfg(linear_only=True, epochs=2000, sched="cos", warmup=0.05),
    "ls01": base_cfg(ls=0.1),
    "ls01_e2000cos": base_cfg(ls=0.1, epochs=2000, sched="cos", warmup=0.05),
    "supcon": base_cfg(supcon_w=1.0),
    "supcon03": base_cfg(supcon_w=0.3),
    "recon": base_cfg(recon_w=1.0),
    "recon01": base_cfg(recon_w=0.1),
    "ema": base_cfg(ema=0.999),
    "itq": base_cfg(itq=True),
    "fdrop": base_cfg(fdrop_p=0.1),
    "mlp512": base_cfg(mlp_head=512),
    "h512e2000cos": base_cfg(hidden=512, epochs=2000, sched="cos", warmup=0.05),
    "h512_ema": base_cfg(hidden=512, ema=0.999),
    "h1024e2000cos": base_cfg(hidden=1024, epochs=2000, sched="cos", warmup=0.05),
    "h1024_wd1e2": base_cfg(hidden=1024, wd=1e-2),
    # ---- v5: family vs single-head ablation (canonical protocol)
    "single_linear": base_cfg(heads=["linear"], head_w=hw(lin=1.0, mlp=0.0, cos=0.0)),
    "single_mlp": base_cfg(heads=["mlp"], head_w=hw(lin=0.0, mlp=1.0, cos=0.0)),
    "single_cos": base_cfg(heads=["cos"], head_w=hw(lin=0.0, mlp=0.0, cos=1.0)),
    "pair_lin_mlp": base_cfg(heads=["linear", "mlp"], head_w=hw(lin=1.0, mlp=1.0, cos=0.0)),
    "single_cos_cov": base_cfg(heads=["cos"], head_w=hw(lin=0.0, mlp=0.0, cos=1.0), lam_cov=1.0),
    "single_cos_proto": base_cfg(heads=["cos"], head_w=hw(lin=0.0, mlp=0.0, cos=1.0), proto_w=1.0),
    "single_cos_covproto": base_cfg(heads=["cos"], head_w=hw(lin=0.0, mlp=0.0, cos=1.0), lam_cov=1.0, proto_w=1.0),
    # ---- v3: rate distillation (wide-code teacher -> 64-bit student) & self-ensemble KD
    "kd512": base_cfg(teacher_k=512, kd_w=1.0, teacher_epochs=800),
    "kd256": base_cfg(teacher_k=256, kd_w=1.0, teacher_epochs=800),
    "kd512_2k": base_cfg(teacher_k=512, kd_w=1.0, teacher_epochs=2000),
    "kd512_03": base_cfg(teacher_k=512, kd_w=0.3, teacher_epochs=800),
    "selfkd3": base_cfg(ens_n=3, kd_w=1.0),
    # ---- v3: combinations of the promising knobs
    "proto_h512": base_cfg(proto_w=1.0, hidden=512),
    "proto_e2000cos": base_cfg(proto_w=1.0, epochs=2000, sched="cos", warmup=0.05),
    "proto_h512_e2000cos": base_cfg(proto_w=1.0, hidden=512, epochs=2000, sched="cos", warmup=0.05),
    "proto01_h512": base_cfg(proto_w=0.1, hidden=512),
    "proto_h512_ls": base_cfg(proto_w=1.0, hidden=512, ls=0.1),
    "proto_itq": base_cfg(proto_w=1.0, itq=True),
    "proto_ema": base_cfg(proto_w=1.0, ema=0.999),
    "proto_noise": base_cfg(proto_w=1.0, aug="noise", aug_sigma=0.1),
    "supcon_proto": base_cfg(supcon_w=0.3, proto_w=0.5),
    "recon_proto": base_cfg(recon_w=0.1, proto_w=1.0),
    # ---- v4: cov (bit-decorrelation) is the winner of batch-1; sweep + combos
    "cov03": base_cfg(lam_cov=0.3),
    "cov3": base_cfg(lam_cov=3.0),
    "cov1proto": base_cfg(lam_cov=1.0, proto_w=1.0),
    "cov1noise": base_cfg(lam_cov=1.0, aug="noise", aug_sigma=0.1),
    "cov1proto_noise": base_cfg(lam_cov=1.0, proto_w=1.0, aug="noise", aug_sigma=0.1),
    "cov1proto_noise_wd": base_cfg(lam_cov=1.0, proto_w=1.0, aug="noise", aug_sigma=0.1, wd=1e-2),
    "cov1noise05": base_cfg(lam_cov=1.0, aug="noise", aug_sigma=0.5),
    "cov1_bal": base_cfg(lam_cov=1.0, lam_bal=0.1),
    "cov1_ls": base_cfg(lam_cov=1.0, ls=0.1),
    "cov1_h512": base_cfg(lam_cov=1.0, hidden=512),
    "cov1_e2000cos": base_cfg(lam_cov=1.0, epochs=2000, sched="cos", warmup=0.05),
    "cov1proto_e2000cos": base_cfg(lam_cov=1.0, proto_w=1.0, epochs=2000, sched="cos", warmup=0.05),
    "cov1kd256": base_cfg(lam_cov=1.0, teacher_k=256, kd_w=1.0, teacher_epochs=800),
}


# ----------------------------------------------------------------------------- main
def teacher_logits(Fn_tr, ytr, seed=0, T=1.0):
    """Soft targets from a linear probe on the clean 768-d features."""
    torch.manual_seed(seed)
    A = torch.tensor(Fn_tr, dtype=torch.float32); yt = torch.tensor(ytr, dtype=torch.long)
    lin = torch.nn.Linear(Fn_tr.shape[1], 100)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(300):
        opt.zero_grad(); F.cross_entropy(lin(A), yt).backward(); opt.step()
    with torch.no_grad():
        return F.softmax(lin(A) / T, dim=1)


def build_teacher(cfg, Ftr, ytr, seed):
    """Rate-distillation teacher: a wider-code SSC net (teacher_k bits) or a self-ensemble."""
    tcfg = dict(cfg)
    tcfg.update(teacher_k=0, ens_n=0, distill_w=0.0, kd_w=0.0, teacher_epochs=0, itq=False)
    if cfg["teacher_epochs"] > 0:
        tcfg["epochs"] = cfg["teacher_epochs"]
        if cfg["sched"] == "const" and cfg["teacher_epochs"] > cfg["epochs"]:
            tcfg["sched"], tcfg["warmup"] = "cos", 0.05
    kt = cfg["teacher_k"] if cfg["teacher_k"] > 0 else 64
    n = cfg["ens_n"] if cfg["ens_n"] > 1 else 1
    nets = [learn(Ftr, ytr, kt, tcfg, seed=seed * 7919 + i) for i in range(n)]
    A = torch.tensor(Ftr, dtype=torch.float32)
    logits = None
    with torch.no_grad():
        for net in nets:
            bits, _ = net(A)
            hi = net.heads_info
            lg = sum(hi["heads"][h](bits) for h in hi["use"]) / max(len(hi["use"]), 1)
            logits = lg if logits is None else logits + lg
    return F.softmax(logits / n / cfg["kd_t"], dim=1)


def run(name, cfg, k, split_seed, hash_seed, Fm, y, cvfolds=0, probetv=False, steps=1000, lr=3e-3):
    tr, te = get_split(Fm, y, split_seed)
    Fn = preprocess(Fm, tr, cfg["prep"])
    tl = None
    if cfg["teacher_k"] > 0 or cfg["ens_n"] > 1:
        tl = build_teacher(cfg, Fn[tr], y[tr], hash_seed)
    elif cfg["distill_w"] > 0 or cfg["kd_w"] > 0:
        tl = teacher_logits(Fn[tr], y[tr], seed=hash_seed, T=cfg["kd_t"])
    t0 = time.time()
    net = learn(Fn[tr], y[tr], k, cfg, seed=hash_seed, teacher=tl)
    train_s = time.time() - t0
    if cfg["itq"]:
        # post-hoc orthogonal rotation on the training split's continuous codes
        _, Ztr = codes_z(net, Fn[tr])
        R = itq_rotate(Ztr)
        if cvfolds > 1:
            _, Z_all = codes_z(net, Fn)
            p = probes_cv(sign_codes(Z_all @ R), y, folds=cvfolds)
        else:
            _, Zte = codes_z(net, Fn[te])
            p = probes(sign_codes(Ztr @ R), y[tr], sign_codes(Zte @ R), y[te])
    elif cvfolds > 1:
        p = probes_cv(codes(net, Fn), y, folds=cvfolds)
    elif probetv:
        p = probes_tv(codes(net, Fn[tr]), y[tr], codes(net, Fn[te]), y[te], steps=steps, seed=hash_seed, lr=lr)
    else:
        p = probes(codes(net, Fn[tr]), y[tr], codes(net, Fn[te]), y[te])
    rec = {"variant": name, "k": k, "split_seed": split_seed, "hash_seed": hash_seed,
           "bpp": k / (224 * 224), "probetv": probetv, "probe_lr": lr, "probe_steps": steps,
           "train_sec": round(train_s, 1), **p}
    rec["mean5"] = float(np.mean([p[x] for x in P5]))
    return rec


# ----------------------------------------------------------------------------- full-train protocol (126k -> val5000)
def load_full(dirpath):
    Ftr = np.load(os.path.join(dirpath, "F_train.npy")).astype(np.float32)
    ytr = np.load(os.path.join(dirpath, "y_train.npy")).astype(np.int64)
    Fva = np.load(os.path.join(dirpath, "F_val.npy")).astype(np.float32)
    yva = np.load(os.path.join(dirpath, "y_val.npy")).astype(np.int64)
    return Ftr, ytr, Fva, yva


def preprocess_pair(Ftr, Fva, mode="std"):
    mu = Ftr.mean(0); sd = Ftr.std(0) + 1e-8
    if mode == "std":
        return (Ftr - mu) / sd, (Fva - mu) / sd
    if mode == "l2":
        a = (Ftr - mu) / sd; b = (Fva - mu) / sd
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9), b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    raise ValueError(mode)


def _train_probe_mb(model, A, yt, steps=1000, bs=4096, lr=3e-3, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = A.shape[0]; bs = min(bs, n)
    g = torch.Generator().manual_seed(seed + 999); it = 0
    while it < steps:
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(); F.cross_entropy(model(A[idx]), yt[idx]).backward(); opt.step()
            it += 1
            if it >= steps:
                break
    return model.eval()


def _knn_pred(Btr, ytr, Bte, k=20, chunk=512, nclass=100):
    An = Btr / (np.linalg.norm(Btr, axis=1, keepdims=True) + 1e-9)
    Q = Bte / (np.linalg.norm(Bte, axis=1, keepdims=True) + 1e-9)
    pred = np.empty(len(Q), dtype=np.int64)
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ An.T
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        for r in range(part.shape[0]):
            pred[s + r] = np.bincount(ytr[part[r]], minlength=nclass).argmax()
        del S
    return pred


def _knn_tv(Btr, ytr, Bte, yte, k=20, chunk=512, nclass=100):
    pred = _knn_pred(Btr, ytr, Bte, k=k, chunk=chunk, nclass=nclass)
    return float((pred == yte).mean())


def _fewshot_tv(Btr, ytr, Bte, yte, episodes=400, nway=5, nshot=5, seed=0, nclass=100):
    rng = np.random.RandomState(seed)
    by_tr = {c: np.where(ytr == c)[0] for c in range(nclass)}
    by_te = {c: np.where(yte == c)[0] for c in range(nclass)}
    An = Btr / (np.linalg.norm(Btr, axis=1, keepdims=True) + 1e-9)
    Q = Bte / (np.linalg.norm(Bte, axis=1, keepdims=True) + 1e-9)
    accs = []
    for _ in range(episodes):
        cls = rng.choice(nclass, nway, replace=False); sup, qry, lab = [], [], []; ok = True
        for ci, c in enumerate(cls):
            itr = by_tr[c].copy(); rng.shuffle(itr)
            ite = by_te[c].copy(); rng.shuffle(ite)
            nq = min(10, len(ite))
            if len(itr) < nshot or nq < 1:
                ok = False; break
            sup += list(itr[:nshot]); qry += list(ite[:nq]); lab += [ci] * nq
        if not ok:
            continue
        S2 = Q[qry] @ An[sup].T
        accs.append(float((np.repeat(np.arange(nway), nshot)[S2.argmax(1)] == np.array(lab)).mean()))
    return float(np.mean(accs))


def _map10_tv(Bte, yte, k=10, chunk=1024):
    Q = Bte / (np.linalg.norm(Bte, axis=1, keepdims=True) + 1e-9)
    aps = []
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ Q.T
        rows = np.arange(S.shape[0]); S[rows, s + rows] = -1
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        srt = np.take_along_axis(S, top, axis=1); order = np.argsort(-srt, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        rel = (yte[top] == yte[s:s + chunk, None])
        prec = np.cumsum(rel, axis=1) / np.arange(1, k + 1)[None, :]
        aps.append(((prec * rel).sum(1) / np.maximum(rel.sum(1), 1)).astype(np.float64))
        del S
    return float(np.concatenate(aps).mean())


def probes_tv(Btr, ytr, Bte, yte, steps=1000, bs=4096, seed=0, lr=3e-3, nclass=100):
    """Protocols on codes: heads trained on 126k train codes, evaluated on val5000 (no overlap)."""
    torch.manual_seed(seed)
    mu, sd = Btr.mean(0), Btr.std(0) + 1e-8
    A = torch.tensor((Btr - mu) / sd, dtype=torch.float32); T = torch.tensor((Bte - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long); out = {}
    specs = [("linear", lambda k: torch.nn.Linear(k, nclass)),
             ("mlp", lambda k: torch.nn.Sequential(torch.nn.Linear(k, 512), torch.nn.GELU(),
                                                   torch.nn.Dropout(0.1), torch.nn.Linear(512, nclass))),
             ("cosine", lambda k: Cos(k, nclass))]
    for hname, mk in specs:
        m = _train_probe_mb(mk(Btr.shape[1]), A, yt, steps=steps, bs=bs, seed=seed, lr=lr)
        with torch.no_grad():
            out[hname] = float((m(T).argmax(1).numpy() == yte).mean())
            if hname == "linear":
                out["linear_train"] = float((m(A[:8192]).argmax(1).numpy() == ytr[:8192]).mean())
    out["knn"] = _knn_tv(Btr, ytr, Bte, yte, nclass=nclass)
    out["fewshot"] = _fewshot_tv(Btr, ytr, Bte, yte, seed=seed, nclass=nclass)
    out["map10"] = _map10_tv(Bte, yte)
    return out


def probes_tv_pred(Btr, ytr, Bte, yte, steps=1000, bs=4096, seed=0, lr=3e-3, nclass=100):
    """Same protocol as probes_tv, but also returns per-image predictions/logits (for bootstrap)."""
    torch.manual_seed(seed)
    mu, sd = Btr.mean(0), Btr.std(0) + 1e-8
    A = torch.tensor((Btr - mu) / sd, dtype=torch.float32); T = torch.tensor((Bte - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long); out = {}; preds = {}
    specs = [("mlp", lambda k: torch.nn.Sequential(torch.nn.Linear(k, 512), torch.nn.GELU(),
                                                   torch.nn.Dropout(0.1), torch.nn.Linear(512, nclass))),
             ("cosine", lambda k: Cos(k, nclass)),
             ("linear", lambda k: torch.nn.Linear(k, nclass))]
    logits = {}
    for hname, mk in specs:
        m = _train_probe_mb(mk(Btr.shape[1]), A, yt, steps=steps, bs=bs, seed=seed, lr=lr)
        with torch.no_grad():
            lg = m(T).numpy()
        preds[hname] = lg.argmax(1)
        logits[hname] = lg
        out[hname] = float((preds[hname] == yte).mean())
        if hname == "linear":
            with torch.no_grad():
                out["linear_train"] = float((m(A[:8192]).argmax(1).numpy() == ytr[:8192]).mean())
    preds["knn"] = _knn_pred(Btr, ytr, Bte, nclass=nclass)
    out["knn"] = float((preds["knn"] == yte).mean())
    out["fewshot"] = _fewshot_tv(Btr, ytr, Bte, yte, seed=seed, nclass=nclass)
    out["map10"] = _map10_tv(Bte, yte)
    return out, preds, logits


OUT_CTX = {"path": ""}
save_logits = False


def run_full(name, cfg, k, hash_seed, D_F, ytr, D_V, yva, steps=1000, lr=3e-3, savepred=False):
    Fn_tr, Fn_va = preprocess_pair(D_F, D_V, cfg["prep"])
    t0 = time.time()
    net = learn(Fn_tr, ytr, k, cfg, seed=hash_seed)
    train_s = time.time() - t0
    Btr = codes(net, Fn_tr); Bte = codes(net, Fn_va)
    t1 = time.time()
    logits = None
    if savepred:
        p, preds, logits = probes_tv_pred(Btr, ytr, Bte, yva, steps=steps, seed=hash_seed, lr=lr)
    else:
        p, preds = probes_tv(Btr, ytr, Bte, yva, steps=steps, seed=hash_seed, lr=lr), None
    rec = {"variant": name, "k": k, "fulltrain": True, "n_train": int(len(ytr)), "hash_seed": hash_seed,
           "bpp": k / (224 * 224), "probe_lr": lr, "probe_steps": steps,
           "train_sec": round(train_s, 1), "probe_sec": round(time.time() - t1, 1), **p,
           "mean5": float(np.mean([p[x] for x in P5]))}
    if preds is not None:
        rec["preds"] = {h: np.asarray(v, dtype=np.int64).tolist() for h, v in preds.items()}
    if logits is not None and save_logits:
        lpath = os.path.splitext(OUT_CTX.get("path", ""))[0] + f"_logits_seed{hash_seed}.npz"
        np.savez_compressed(lpath, **{f"logits_{h}": v.astype(np.float32) for h, v in logits.items()},
                            y_val=yva)
        rec["logits_npz"] = lpath
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="base")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--splits", default="0")
    ap.add_argument("--cvfolds", type=int, default=0)
    ap.add_argument("--set", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "12")))
    ap.add_argument("--dir", default=D)
    ap.add_argument("--clean", action="store_true", help="reference: probes on raw 768-d features")
    ap.add_argument("--fulltrain", action="store_true", help="train on F_train (126k) and eval on val5000")
    ap.add_argument("--probetv", action="store_true", help="4k mode with the fixed minibatch head protocol")
    ap.add_argument("--label", default="", help="variant label used in records (default: variant name + cfg suffix)")
    ap.add_argument("--steps", type=int, default=1000, help="probe steps for the full-train protocol")
    ap.add_argument("--probe-lr", type=float, default=3e-3, help="fixed probe lr (same for clean and all k)")
    ap.add_argument("--savepred", action="store_true", help="save per-image predictions (for paired bootstrap)")
    ap.add_argument("--savelogits", action="store_true", help="also dump val logits per head to <out>_logits_seed<k>.npz")
    ap.add_argument("--featfile", default="", help="override 4k-mode feature file (backbone generalisation)")
    ap.add_argument("--yfile", default="", help="override 4k-mode label file")
    args = ap.parse_args()
    global save_logits
    save_logits = bool(getattr(args, "savelogits", False))
    OUT_CTX["path"] = args.out or ""
    torch.set_num_threads(args.threads)
    if args.fulltrain:
        D_F, ytr, D_V, yva = load_full(args.dir)
        splits0 = [int(s) for s in args.splits.split(",")]
        if args.clean:
            Fn_tr, Fn_va = preprocess_pair(D_F, D_V, "std")
            if args.savepred:
                p, preds, _ = probes_tv_pred(Fn_tr, ytr, Fn_va, yva, steps=args.steps, seed=0, lr=args.probe_lr)
            else:
                p, preds = probes_tv(Fn_tr, ytr, Fn_va, yva, steps=args.steps, seed=0, lr=args.probe_lr), None
            rec = {"variant": "clean768", "k": 768, "fulltrain": True, "hash_seed": 0,
                   "bpp": 768 / (224 * 224), "probe_lr": args.probe_lr, "probe_steps": args.steps, **p,
                   "mean5": float(np.mean([p[x] for x in P5]))}
            if preds is not None:
                rec["preds"] = {h: np.asarray(v, dtype=np.int64).tolist() for h, v in preds.items()}
            out = args.out or os.path.join(RES, f"ssc_struct_{args.tag or 'fullclean'}.json")
            json.dump({"tag": args.tag, "fulltrain": True, "runs": [rec]}, open(out, "w"), indent=2)
            print(f"clean768 fulltrain mean5={rec['mean5']:.4f} lin={p['linear']:.4f} "
                  f"mlp={p['mlp']:.4f} cos={p['cosine']:.4f} knn={p['knn']:.4f} "
                  f"5w5s={p['fewshot']:.4f} mAP10={p['map10']:.4f}", flush=True)
            return
        names = [v for v in args.variants.split(",") if v]
        seeds = [int(s) for s in args.seeds.split(",")]
        out = args.out or os.path.join(RES, f"ssc_struct_{args.tag or 'full'}.json")
        res = {"tag": args.tag, "variants": names, "k": args.k, "seeds": seeds, "fulltrain": True,
               "n_train": int(len(ytr)), "runs": []}
        if os.path.exists(out):
            try:
                res["runs"] = json.load(open(out)).get("runs", [])
            except Exception:
                pass
        for name in names:
            cfg = base_cfg(**VARIANTS[name]); cfg_name = args.label or name
            if args.set:
                for kv in args.set.split(","):
                    if not kv.strip():
                        continue
                    kk, vv = kv.split("=", 1)
                    try:
                        vv = json.loads(vv)
                    except Exception:
                        pass
                    cfg[kk] = vv
                if not args.label:
                    cfg_name = f"{name}[{args.set}]"
            print(f"\n=== FULL {cfg_name} k={args.k} cfg="
                  f"{ {kk: vv for kk, vv in cfg.items() if kk not in ('heads', 'head_w')} }", flush=True)
            for sd in seeds:
                rec = run_full(cfg_name, cfg, args.k, sd, D_F, ytr, D_V, yva, steps=args.steps,
                               lr=args.probe_lr, savepred=args.savepred)
                res["runs"].append(rec)
                print(f"FULL {cfg_name} k={args.k} sd={sd} mean5={rec['mean5']:.4f} "
                      f"lin={rec['linear']:.4f} mlp={rec['mlp']:.4f} cos={rec['cosine']:.4f} "
                      f"knn={rec['knn']:.4f} 5w5s={rec['fewshot']:.4f} mAP10={rec['map10']:.4f} "
                      f"lin_tr={rec['linear_train']:.3f} train={rec['train_sec']}s probe={rec['probe_sec']}s",
                      flush=True)
                json.dump(res, open(out, "w"), indent=2)
        print("saved", out, flush=True)
        return
    Fm = np.load(args.featfile or os.path.join(args.dir, "F_val.npy"))
    y = np.load(args.yfile or os.path.join(args.dir, "y_val.npy"))
    splits0 = [int(s) for s in args.splits.split(",")]
    if args.clean:
        recs = []
        for sp in splits0:
            tr, te = get_split(Fm, y, sp)
            Fn = preprocess(Fm, tr, "std")
            if args.probetv:
                p = probes_tv(Fn[tr], y[tr], Fn[te], y[te], steps=args.steps, seed=0, lr=args.probe_lr)
            else:
                p = probes(Fn[tr], y[tr], Fn[te], y[te])
            lab = f"clean{Fm.shape[1]}"
            recs.append({"variant": lab, "k": int(Fm.shape[1]), "split_seed": sp, "hash_seed": 0,
                         "probetv": bool(args.probetv), "probe_lr": args.probe_lr,
                         "probe_steps": args.steps, "bpp": Fm.shape[1] / (224 * 224), **p,
                         "mean5": float(np.mean([p[x] for x in P5]))})
            print(f"{lab} split={sp} mean5={np.mean([p[x] for x in P5]):.4f} "
                  f"lin={p['linear']:.4f} mlp={p['mlp']:.4f} cos={p['cosine']:.4f} "
                  f"knn={p['knn']:.4f} 5w5s={p['fewshot']:.4f} mAP10={p['map10']:.4f}", flush=True)
        if args.out:
            json.dump({"tag": args.tag, "runs": recs}, open(args.out, "w"), indent=2)
            print("saved", args.out, flush=True)
        return
    names = [v for v in args.variants.split(",") if v]
    seeds = [int(s) for s in args.seeds.split(",")]
    splits = [int(s) for s in args.splits.split(",")]
    out = args.out or os.path.join(RES, f"ssc_struct_{args.tag or 'run'}.json")
    res = {"tag": args.tag, "variants": names, "k": args.k, "seeds": seeds, "splits": splits,
           "cvfolds": args.cvfolds, "runs": []}
    if os.path.exists(out):
        try:
            res["runs"] = json.load(open(out)).get("runs", [])
        except Exception:
            pass
    for name in names:
        cfg = base_cfg(**VARIANTS[name]); cfg_name = args.label or name
        if args.set:
            for kv in args.set.split(","):
                if not kv.strip():
                    continue
                kk, vv = kv.split("=", 1)
                try:
                    vv = json.loads(vv)
                except Exception:
                    pass
                cfg[kk] = vv
            if not args.label:
                cfg_name = f"{name}[{args.set}]"
        if args.probetv and not args.label:
            cfg_name += "@tv"
        print(f"\n=== {cfg_name} cfg={ {k: v for k, v in cfg.items() if k not in ('heads', 'head_w')} }", flush=True)
        t0 = time.time()
        for sp in splits:
            for sd in seeds:
                rec = run(cfg_name, cfg, args.k, sp, sd, Fm, y, cvfolds=args.cvfolds,
                          probetv=args.probetv, steps=args.steps, lr=args.probe_lr)
                res["runs"].append(rec)
                print(f"{cfg_name} k={args.k} sp={sp} sd={sd} mean5={rec['mean5']:.4f} "
                      f"lin={rec['linear']:.4f} mlp={rec['mlp']:.4f} cos={rec['cosine']:.4f} "
                      f"knn={rec['knn']:.4f} 5w5s={rec['fewshot']:.4f} mAP10={rec['map10']:.4f} "
                      f"lin_tr={rec['linear_train']:.3f} {rec['train_sec']}s", flush=True)
                json.dump(res, open(out, "w"), indent=2)
        print(f"=== {cfg_name} done in {time.time()-t0:.1f}s", flush=True)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
