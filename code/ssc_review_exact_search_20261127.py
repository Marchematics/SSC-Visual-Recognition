"""Shared exact sign-code search and fixed-archive evaluation, remote only."""
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def search(query, query_labels, gallery, gallery_labels, sign_codes=False,
           query_ids=None, gallery_ids=None):
    perm = np.random.default_rng(2718).permutation(len(gallery_labels))
    g = gallery[perm]
    if not sign_codes:
        query, g = F.normalize(query), F.normalize(g)
    elif not (bool(((query == 1) | (query == -1)).all()) and
              bool(((g == 1) | (g == -1)).all())):
        raise ValueError('Exact Hamming path requires +/-1 signs')
    gy = torch.as_tensor(np.asarray(gallery_labels)[perm], device=g.device)
    qy = torch.as_tensor(query_labels, device=g.device)
    gallery_ids = None if gallery_ids is None else np.asarray(gallery_ids)[perm]
    denominator = torch.arange(1, len(g) + 1, device=g.device)
    aps, recalls = [], []
    for start in range(0, len(query), 128):
        stop = min(start + 128, len(query))
        similarity = query[start:stop] @ g.T
        valid = torch.ones_like(similarity, dtype=torch.bool)
        if query_ids is not None:
            valid = torch.as_tensor(np.asarray(query_ids)[start:stop, None] != gallery_ids[None, :],
                                    device=g.device)
            similarity.masked_fill_(~valid, -torch.inf)
        if sign_codes:
            finite = similarity[valid]
            if not torch.equal(finite, finite.round()):
                raise ValueError('Sign dot product lost its integer tie groups')
        order = similarity.argsort(dim=1, descending=True, stable=True)
        relevant = (qy[start:stop, None] == gy[order]) & valid.gather(1, order)
        total = ((qy[start:stop, None] == gy[None, :]) & valid).sum(1)
        if bool((total < 1).any()):
            raise ValueError('Query lacks a relevant gallery item')
        ap = (relevant * relevant.cumsum(1) / denominator).sum(1) / total
        aps.append(ap.cpu().numpy())
        recalls.append(torch.stack([relevant[:, :k].any(1) for k in (1,5,10)],1).cpu().numpy())
    return np.concatenate(aps), np.concatenate(recalls)


def pack(signs):
    values = signs.detach().cpu().numpy()
    if values.shape[1] % 8 or not np.isin(values, (-1,1)).all():
        raise ValueError('Invalid packed sign message')
    wire = np.packbits(values > 0, axis=1)
    if not np.array_equal(np.unpackbits(wire,axis=1).astype('f4')*2-1,values):
        raise ValueError('Wire replay failed')
    return wire
