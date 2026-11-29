"""Retrain the SSC projection on the FULL ImageNet-100 train split (126k) instead of 4k val.

Six protocols (same semantics as code/icm/ssc_family_train.py):
  linear / MLP / cosine heads trained on train codes, kNN, 5-way-5-shot, mAP@10.
Two eval sets are reported for every run:
  val5000       - the new, correct protocol (train split -> full val)
  valtest1000   - the OLD test set (the 1000 val indices held out by ssc_family_train.py with
                  RandomState(0) permutation), so numbers are directly comparable to the old 0.920.

Baselines for sanity / control:
  --train-source val4000 : old protocol (4000 val images) evaluated on valtest1000 -> must reproduce ~0.920
  --train-source train4k : 4000 train-split images -> val5000 (isolates "more data" from "different source")

Usage:
  python train_full_ssc.py --train-source train_split --ks 64 128 256 --seeds 0 1 2 \
      --epochs 60 --bs 4096 --probe-steps 1000 --out results/icm/ssc_train_full.json
"""
import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F

DIR = os.environ.get("SSC_DATA_DIR", "data/icm/ssc")
CLASSES = 100


class Hash(torch.nn.Module):
    def __init__(self, d, k, hidden=256):
        super().__init__()
        self.f1 = torch.nn.Linear(d, hidden)
        self.f2 = torch.nn.Linear(hidden, k)
        torch.nn.init.normal_(self.f2.weight, std=1.0 / np.sqrt(hidden))
        torch.nn.init.zeros_(self.f2.bias)
        self.b = torch.nn.Parameter(torch.zeros(k))

    def forward(self, x):
        z = self.f2(torch.nn.functional.gelu(self.f1(x))) + self.b
        hard = torch.sign(z)
        hard = torch.where(hard == 0, torch.ones_like(hard), hard)
        return hard + (z - z.detach()), z


class Cos(torch.nn.Module):
    def __init__(self, d, c):
        super().__init__()
        self.W = torch.nn.Parameter(torch.randn(c, d) * 0.01)
        self.t = 0.1

    def forward(self, x):
        return torch.nn.functional.normalize(x, dim=1) @ torch.nn.functional.normalize(self.W, dim=1).t() / self.t


class ProtoHead(torch.nn.Module):
    """Cosine classifier against the current-batch class prototypes of the code. No parameters.

    Ported from method-improve (task-4): prototypes = mean hard code per class in the minibatch,
    so the loss directly shapes the Hamming geometry the downstream cosine/kNN probes exploit.
    """
    def __init__(self, k, c=CLASSES, t=0.1):
        super().__init__()
        self.k, self.c, self.t = k, c, t

    def forward(self, bits, y):
        P = torch.zeros(self.c, self.k, dtype=bits.dtype, device=bits.device)
        cnt = torch.zeros(self.c, dtype=bits.dtype, device=bits.device)
        P.index_add_(0, y, bits)
        cnt.index_add_(0, y, torch.ones_like(y, dtype=bits.dtype))
        P = P / cnt.clamp(min=1)[:, None]
        return F.normalize(bits, dim=1) @ F.normalize(P, dim=1).t() / self.t


def make_heads(k):
    return {"linear": torch.nn.Linear(k, CLASSES),
            "mlp": torch.nn.Sequential(torch.nn.Linear(k, 256), torch.nn.GELU(), torch.nn.Linear(256, CLASSES)),
            "cos": Cos(k, CLASSES)}


def learn(A, yt, k, mode, seed=0, epochs=60, bs=4096, hidden=256, lam_bal=0.1, lr=5e-3, wd=1e-4,
          dev="cpu", lam_cov=0.0, proto_w=0.0, proto_t=0.1):
    """A: float32 tensor (n,d) already normalized (already on `dev`); yt: long tensor.
    Shuffled minibatch AdamW. `dev` may be cuda:N -- identical math, just faster."""
    torch.manual_seed(seed)
    n = A.shape[0]
    net = Hash(A.shape[1], k, hidden=hidden).to(dev)
    heads = {h: m.to(dev) for h, m in make_heads(k).items()}
    use = list(heads) if mode == "family" else ["linear"]
    params = list(net.parameters()) + [p for h in use for p in heads[h].parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    proto = ProtoHead(k, CLASSES, proto_t).to(dev) if proto_w > 0 else None
    g = torch.Generator().manual_seed(seed + 12345)
    bs = min(bs, n)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, bs):
            idx = perm[s:s + bs].to(dev)
            opt.zero_grad()
            bits, z = net(A[idx])
            loss = sum(torch.nn.functional.cross_entropy(heads[h](bits), yt[idx]) for h in use) / len(use)
            loss = loss + lam_bal * (z.mean(0) ** 2).sum() / k
            if lam_cov > 0:
                zc = z - z.mean(0)
                C = zc.t() @ zc / z.shape[0]
                off = C - torch.diag_embed(torch.diagonal(C))
                loss = loss + lam_cov * (off ** 2).mean()
            if proto is not None:
                loss = loss + proto_w * F.cross_entropy(proto(bits, yt[idx]), yt[idx])
            loss.backward()
            opt.step()
    return net


@torch.no_grad()
def codes(net, A, chunk=32768):
    out = []
    for s in range(0, A.shape[0], chunk):
        b, _ = net(A[s:s + chunk])
        out.append(b.cpu())
    return torch.cat(out, 0).numpy().astype(np.float32)


def train_probe(model, A, yt, steps=1000, bs=4096, lr=1e-2, wd=1e-4, seed=0, dev="cpu"):
    model = model.to(dev)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n = A.shape[0]
    bs = min(bs, n)
    g = torch.Generator().manual_seed(seed + 999)
    it = 0
    while it < steps:
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, bs):
            idx = perm[s:s + bs].to(dev)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(A[idx]), yt[idx]).backward()
            opt.step()
            it += 1
            if it >= steps:
                break
    return model


@torch.no_grad()
def predict(model, T):
    return model(T).argmax(1).cpu().numpy()


def predict_acc(model, T, yte):
    return float((predict(model, T) == yte).mean())


def knn_acc(Btr, ytr, Bte, yte, k=20, chunk=512):
    An = Btr / (np.linalg.norm(Btr, axis=1, keepdims=True) + 1e-9)
    Q = Bte / (np.linalg.norm(Bte, axis=1, keepdims=True) + 1e-9)
    pred = np.empty(len(Q), dtype=np.int64)
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ An.T
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        for r in range(part.shape[0]):
            pred[s + r] = np.bincount(ytr[part[r]], minlength=CLASSES).argmax()
        del S
    return float((pred == yte).mean())


def fewshot_acc(Btr, ytr, Bte, yte, episodes=400, nway=5, nshot=5, seed=0):
    An = Btr / (np.linalg.norm(Btr, axis=1, keepdims=True) + 1e-9)
    Q = Bte / (np.linalg.norm(Bte, axis=1, keepdims=True) + 1e-9)
    by_tr = {c: np.where(ytr == c)[0] for c in range(CLASSES)}
    by_te = {c: np.where(yte == c)[0] for c in range(CLASSES)}
    rng = np.random.RandomState(seed)
    accs = []
    for _ in range(episodes):
        cls = rng.choice(CLASSES, nway, replace=False)
        sup, qry, lab = [], [], []
        ok = True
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
        pred = np.repeat(np.arange(nway), nshot)[S2.argmax(1)]
        accs.append(float((pred == np.array(lab)).mean()))
    return float(np.mean(accs))


def map10(Bte, yte, k=10, chunk=1024):
    Q = Bte / (np.linalg.norm(Bte, axis=1, keepdims=True) + 1e-9)
    aps = []
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ Q.T
        rows = np.arange(S.shape[0])
        S[rows, s + rows] = -1
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        # order top-k by similarity
        srt = np.take_along_axis(S, top, axis=1)
        order = np.argsort(-srt, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        rel = (yte[top] == yte[s:s + chunk, None])
        prec = np.cumsum(rel, axis=1) / np.arange(1, k + 1)[None, :]
        aps.append(((prec * rel).sum(1) / np.maximum(rel.sum(1), 1)).astype(np.float64))
        del S
    return float(np.concatenate(aps).mean())


def run_probes(Btr, ytr, evals, steps=1000, bs=4096, seed=0, dev="cpu", lr=1e-2, wd=1e-4,
               want_preds=False, skip_extra=False):
    """evals: {name: (Bte, yte)}. Returns {name: {6 metrics}} (+ {name: preds} if want_preds)."""
    torch.manual_seed(seed)
    mu, sd = Btr.mean(0), Btr.std(0) + 1e-8
    A = torch.tensor((Btr - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.long, device=dev)
    Ts = {n: torch.tensor((b - mu) / sd, dtype=torch.float32, device=dev) for n, (b, _) in evals.items()}
    out = {n: {} for n in evals}
    preds = {}
    for hname, mk in [("linear", lambda k: torch.nn.Linear(k, CLASSES)),
                      ("mlp", lambda k: torch.nn.Sequential(torch.nn.Linear(k, 512), torch.nn.GELU(),
                                                            torch.nn.Dropout(0.1), torch.nn.Linear(512, CLASSES))),
                      ("cosine", lambda k: Cos(k, CLASSES))]:
        m = train_probe(mk(Btr.shape[1]), A, yt, steps=steps, bs=bs, seed=seed, dev=dev, lr=lr, wd=wd)
        for n, (b, y) in evals.items():
            pr = predict(m, Ts[n])
            out[n][hname] = float((pr == y).mean())
            if want_preds and hname == "linear":
                preds[n] = pr
    if skip_extra:  # used only for per-image prediction dumps (linear/MLP/cos already done)
        return (out, preds) if want_preds else out
    for n, (b, y) in evals.items():
        out[n]["knn"] = knn_acc(Btr, ytr, b, y)
        out[n]["fewshot"] = fewshot_acc(Btr, ytr, b, y, seed=seed)
        out[n]["map10"] = map10(b, y)
    return (out, preds) if want_preds else out


def load_split(args):
    F = y = None
    if args.train_source in ("train_split", "train4k", "combined"):
        F = np.load(os.path.join(DIR, "F_train.npy")).astype(np.float32)
        y = np.load(os.path.join(DIR, "y_train.npy")).astype(np.int64)
    Fv = np.load(os.path.join(DIR, "F_val.npy")).astype(np.float32)
    yv = np.load(os.path.join(DIR, "y_val.npy")).astype(np.int64)
    # old split used by ssc_family_train.py (and ssc_v4 / 0.920 numbers)
    idx = np.random.RandomState(0).permutation(len(yv))
    ntr = int(0.8 * len(yv))
    old_tr, old_te = idx[:ntr], idx[ntr:]
    if args.train_source == "train_split":
        Ftr, ytr = F, y
    elif args.train_source == "train4k":
        rs = np.random.RandomState(args.subset_seed)
        sel = rs.choice(len(y), min(args.subset, len(y)), replace=False)
        Ftr, ytr = F[sel], y[sel]
    elif args.train_source == "combined":
        Ftr, ytr = np.concatenate([F, Fv[old_tr]], 0), np.concatenate([y, yv[old_tr]], 0)
    elif args.train_source == "val4000":
        Ftr, ytr = Fv[old_tr], yv[old_tr]
    else:
        raise SystemExit(f"bad train-source {args.train_source}")
    # normalization stats from the *training* data only (old code did the same over val-train)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
    nFtr = (Ftr - mu) / sd
    nFv = (Fv - mu) / sd
    evals = {"val5000": (nFv, yv), "valtest1000": (nFv[old_te], yv[old_te])}
    return nFtr, ytr, evals, {"n_train": int(len(ytr)), "n_val5000": int(len(yv)),
                              "n_valtest1000": int(len(old_te))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DIR)
    ap.add_argument("--out", default=os.path.join(os.environ.get("SSC_RESULTS_DIR", "results/icm"), "ssc_train_full.json"))
    ap.add_argument("--train-source", default="train_split",
                    choices=["train_split", "train4k", "val4000", "combined"])
    ap.add_argument("--subset", type=int, default=4000)
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--ks", nargs="+", type=int, default=[64, 128, 256])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--modes", nargs="+", default=["family"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lam-bal", type=float, default=0.1)
    ap.add_argument("--lam-cov", type=float, default=0.0, help="bit decorrelation (Barlow-style) on pre-sign z")
    ap.add_argument("--proto-w", type=float, default=0.0, help="weight of prototype (cosine-to-batch-prototype) loss")
    ap.add_argument("--proto-t", type=float, default=0.1)
    ap.add_argument("--probe-steps", type=int, default=1000)
    ap.add_argument("--probe-bs", type=int, default=4096)
    ap.add_argument("--probe-lr", type=float, default=1e-2, help="head lr; FIXED for all methods in a table")
    ap.add_argument("--probe-wd", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 (set CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--preds-only", action="store_true",
                    help="skip kNN/5w5s/mAP (they are not needed for prediction dumps; keeps GPU window short)")
    ap.add_argument("--savepred", type=str, default="",
                    help="dir for per-image prediction npz (paired bootstrap); empty = off")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t_all = time.time()
    Ftr, ytr, evals, meta = load_split(args)
    meta.update({k: v for k, v in vars(args).items() if k not in ("dir",)})
    dev = args.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable -> cpu", flush=True); dev = "cpu"
    if dev.startswith("cuda"):
        print("device", dev, torch.cuda.get_device_name(0), flush=True)
    A = torch.tensor(Ftr, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.long, device=dev)
    print(f"train {tuple(Ftr.shape)} val5000 {evals['val5000'][0].shape} "
          f"valtest1000 {evals['valtest1000'][0].shape}", flush=True)
    res = {"meta": meta, "runs": []}
    test1000_idx = np.random.RandomState(0).permutation(5000)[4000:]
    y_val_full = None
    for n_, (bb, yy) in evals.items():
        if n_ == "val5000":
            y_val_full = np.asarray(yy)
    if args.savepred:
        os.makedirs(args.savepred, exist_ok=True)
    for k in args.ks:
        for mode in args.modes:
            for seed in args.seeds:
                t0 = time.time()
                net = learn(A, yt, k, mode, seed=seed, epochs=args.epochs, bs=args.bs,
                            hidden=args.hidden, lam_bal=args.lam_bal, lr=args.lr, wd=args.wd,
                            dev=dev, lam_cov=args.lam_cov, proto_w=args.proto_w,
                            proto_t=args.proto_t)
                Btr = codes(net, A)
                ev = {n: (codes(net, torch.tensor(b, dtype=torch.float32, device=dev)), y)
                      for n, (b, y) in evals.items()}
                t_learn = time.time() - t0
                if args.savepred:
                    p, pr = run_probes(Btr, ytr, ev, steps=args.probe_steps, bs=args.probe_bs,
                                       seed=seed, dev=dev, lr=args.probe_lr, wd=args.probe_wd,
                                       want_preds=True, skip_extra=args.preds_only)
                    variant = "cov1proto" if (args.lam_cov > 0 and args.proto_w > 0) else "base"
                    fn = os.path.join(args.savepred,
                                      f"ssc_pred_{variant}_k{k}_seed{seed}_lr{args.probe_lr:g}.npz")
                    np.savez(fn, y_val=y_val_full,
                             pred_linear=pr["val5000"],
                             pred_linear_test1000=pr["valtest1000"],
                             test1000_idx=test1000_idx,
                             meta=json.dumps({"variant": variant, "k": k, "seed": seed,
                                              "probe_lr": args.probe_lr, "probe_wd": args.probe_wd,
                                              "probe_steps": args.probe_steps, "n_train": meta["n_train"],
                                              "epochs": args.epochs, "bs": args.bs,
                                              "hidden": args.hidden, "lam_bal": args.lam_bal,
                                              "lam_cov": args.lam_cov, "proto_w": args.proto_w,
                                              "acc_val5000_linear": float(round(p["val5000"]["linear"], 5))}))
                else:
                    p = run_probes(Btr, ytr, ev, steps=args.probe_steps, bs=args.probe_bs, seed=seed,
                                   dev=dev, lr=args.probe_lr, wd=args.probe_wd)
                rec = {"k": k, "mode": mode, "seed": seed, "bpp": k / (224 * 224),
                       "train_source": args.train_source, "n_train": meta["n_train"],
                       "hidden": args.hidden, "epochs": args.epochs, "lam_bal": args.lam_bal,
                       "device": dev, "probe_lr": args.probe_lr, "probe_wd": args.probe_wd,
                       "probe_steps": args.probe_steps,
                       "lam_cov": args.lam_cov, "proto_w": args.proto_w, "proto_t": args.proto_t,
                       "secs": round(time.time() - t0, 1), "secs_learn": round(t_learn, 1)}
                for n in p:
                    for m, v in p[n].items():
                        rec[f"{n}_{m}"] = round(v, 5)
                res["runs"].append(rec)
                q = p["val5000"]
                extra = ("" if "knn" not in q else
                         f" knn={q['knn']:.4f} 5w5s={q['fewshot']:.4f} map={q['map10']:.4f}")
                print(f"k={k:3d} {mode:6s} seed={seed} {args.train_source} | "
                      f"v5000 lin={q['linear']:.4f} mlp={q['mlp']:.4f} "
                      f"cos={q['cosine']:.4f}{extra} | "
                      f"vtest1k lin={p['valtest1000']['linear']:.4f} ({rec['secs']}s)", flush=True)
                if args.tag:
                    json.dump(res, open(args.out, "w"), indent=2)
    res["wall_secs"] = round(time.time() - t_all, 1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("saved", args.out, "wall", res["wall_secs"], flush=True)


if __name__ == "__main__":
    main()
