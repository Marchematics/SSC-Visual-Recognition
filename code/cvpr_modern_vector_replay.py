"""Fixed-payload Faiss RaBitQ and TurboQuant source-fitted CPU replay."""
import argparse
import json
import os
from pathlib import Path
import time

import faiss
import numpy as np
import torch
import cvpr_basis_replay as B
import cvpr_vector_replay as V

METHODS = ('rabitq1', 'rabitq2', 'turbo-full2', 'turbo-mse2')


def make_index(method, dimension, seed):
    if method == 'rabitq1': inner = faiss.IndexRaBitQ(dimension, faiss.METRIC_L2, 1)
    elif method == 'rabitq2': inner = faiss.IndexRaBitQ(dimension, faiss.METRIC_L2, 2)
    elif method == 'turbo-full2': inner = faiss.IndexScalarQuantizer(dimension, faiss.ScalarQuantizer.QT_2bit_tq)
    elif method == 'turbo-mse2': inner = faiss.IndexScalarQuantizer(dimension, faiss.ScalarQuantizer.QT_2bit_tqmse)
    else: raise ValueError('unknown method')
    rotation = faiss.RandomRotationMatrix(dimension, dimension)
    rotation.init(seed)
    return faiss.IndexPreTransform(rotation, inner)


def choose_dimension(method, bits, d, seed):
    """Scan actual Faiss code sizes, counting the MSE norm as four wire bytes."""
    extra = 4 if method == 'turbo-mse2' else 0
    for dim in range((d // 8) * 8, 0, -8):
        index = make_index(method, dim, seed)
        size = int(index.sa_code_size())
        if size + extra <= bits // 8:
            return dim, size, index
    return None


def encode_batch(index, method, x, budget_bytes):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all(): raise ValueError('invalid projected data')
    norm_bytes = None
    if method == 'turbo-mse2':
        norm = np.linalg.norm(x, axis=1).astype('<f4')
        if not np.isfinite(norm).all(): raise ValueError('nonfinite vector norm')
        divisor = np.where(norm > 0, norm, 1.).astype(np.float32)
        x = np.ascontiguousarray(x / divisor[:, None])
        norm_bytes = norm.view(np.uint8).reshape(-1, 4)
    code = index.sa_encode(x)
    extra = 4 if norm_bytes is not None else 0
    if code.dtype != np.uint8 or code.ndim != 2 or code.shape[1] + extra > budget_bytes:
        raise ValueError('invalid Faiss code or payload overflow')
    wire = np.zeros((len(x), budget_bytes), dtype=np.uint8)
    wire[:, :code.shape[1]] = code
    if extra: wire[:, code.shape[1]:code.shape[1] + 4] = norm_bytes
    return wire


def decode_batch(index, method, wire):
    wire = np.asarray(wire)
    size = int(index.sa_code_size()); extra = 4 if method == 'turbo-mse2' else 0
    if wire.ndim != 2 or wire.dtype != np.uint8 or wire.shape[1] < size + extra:
        raise ValueError('invalid wire code')
    if np.any(wire[:, size + extra:]): raise ValueError('nonzero payload padding')
    decoded = index.sa_decode(np.ascontiguousarray(wire[:, :size]))
    if extra:
        norms = np.ascontiguousarray(wire[:, size:size + 4]).view('<f4').reshape(-1)
        if not np.isfinite(norms).all() or np.any(norms < 0): raise ValueError('invalid norm')
        decoded *= norms[:, None]
    if not np.isfinite(decoded).all(): raise ValueError('nonfinite decoded vectors')
    return decoded


def transform(index, method, x, mean, std, center, basis, bits, out):
    n = len(x); code = np.empty((n, bits // 8), dtype=np.uint8)
    decoded = np.empty((n, len(mean)), dtype=np.float32)
    for start in range(0, n, 4096):
        raw = np.asarray(x[start:start + 4096], dtype=np.float32)
        if not np.isfinite(raw).all(): raise ValueError('nonfinite features')
        proj = np.ascontiguousarray(((raw - mean) / std - center) @ basis, dtype=np.float32)
        wire = encode_batch(index, method, proj, bits // 8)
        rec = decode_batch(index, method, wire)
        code[start:start + len(raw)] = wire
        decoded[start:start + len(raw)] = rec @ basis.T + center
    V.save_npz(out, codes=code, bits=np.int64(bits))
    return decoded, {'file': out.name, 'sha256': V.sha(out), 'rows': n,
                     'payload_bytes': code.nbytes, 'bytes_per_sample': bits // 8}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--source-pool', choices=('in100','in1k'), default='in100')
    p.add_argument('--include-in1k', action='store_true')
    p.add_argument('--bits', type=int, choices=(128,256,512), default=128)
    p.add_argument('--threads', type=int, default=2); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=1000); p.add_argument('--methods', default=','.join(METHODS))
    a = p.parse_args(); methods = a.methods.split(',')
    if os.environ.get('CUDA_VISIBLE_DEVICES', ''): raise ValueError('CPU only')
    if a.threads < 1 or a.seed < 0 or a.steps < 1 or not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        p.error('invalid options')
    torch.set_num_threads(a.threads); torch.set_default_device('cpu'); faiss.omp_set_num_threads(a.threads)
    targets = dict(V.TARGETS)
    if a.include_in1k: targets['in1k'] = ('F_in1k_train.npy','y_in1k_train.npy','F_in1k_val.npy','y_in1k_val.npy')
    source_file = 'F_train.npy' if a.source_pool == 'in100' else 'F_in1k_train.npy'
    files = sorted({f for names in targets.values() for f in names} | {source_file})
    a.out.mkdir(parents=True, exist_ok=True)
    identity = {'data': {f: V.sha(a.data / f) for f in files},
                'code': {Path(f).name: V.sha(f) for f in (__file__, V.__file__, B.__file__, B.S.__file__)},
                'config': {'bits': a.bits, 'seed': a.seed, 'threads': a.threads, 'steps': a.steps,
                           'source_pool': a.source_pool, 'source_feature': source_file,
                           'include_in1k': a.include_in1k, 'methods': methods},
                'versions': {'faiss': faiss.__version__, 'numpy': np.__version__, 'torch': str(torch.__version__)}}
    rp = a.out / 'result.json'
    result = json.loads(rp.read_text()) if rp.exists() else {'identity': identity, 'models': {}, 'rows': {}, 'skipped': {}, 'complete': False}
    if result['identity'] != identity: raise ValueError('resume identity mismatch')
    source = np.asarray(V.arr(a.data / source_file), dtype=np.float32); d = source.shape[1]
    if not np.isfinite(source).all(): raise ValueError('nonfinite source features')
    params = a.out / 'source_pca.npz'
    if 'source_pca' in result:
        if not params.exists() or V.sha(params) != result['source_pca']: raise ValueError('source PCA changed')
        with np.load(params, allow_pickle=False) as z: mu, sd, center, basis = (z[k] for k in ('mean','std','center','basis'))
    else:
        mu, sd = source.mean(0), source.std(0) + 1e-8
        x = V.zscore(source, mu, sd); center = x.mean(0)
        xc = x.astype(np.float64) - center
        cov = xc.T @ xc / max(1, len(x)-1); del xc, x
        _, vec = np.linalg.eigh(cov); basis = vec[:, ::-1].copy().astype(np.float32)
        V.save_npz(params, mean=mu, std=sd, center=center, basis=basis)
        result['source_pca'] = V.sha(params); V.save_result(rp, result)
    for method in methods:
        choice = choose_dimension(method, a.bits, d, a.seed)
        if choice is None:
            result['skipped'][method] = 'no 8-aligned dimension fits actual Faiss code and mandatory side information'
            V.save_result(rp, result); print('SKIP', method, result['skipped'][method], flush=True); continue
        dim, code_size, fresh = choice
        extra = 4 if method == 'turbo-mse2' else 0
        model_path = a.out / (method + '.faiss')
        if method in result['models']:
            meta = result['models'][method]
            if not model_path.exists() or V.sha(model_path) != meta['sha256'] or meta['dimension'] != dim or meta['faiss_code_bytes'] != code_size:
                raise ValueError('model changed')
            index = faiss.read_index(str(model_path)); print('RESUME', method, flush=True)
        else:
            print('START fit', method, 'dim', dim, flush=True)
            projected = np.ascontiguousarray((V.zscore(source, mu, sd) - center) @ basis[:, :dim], dtype=np.float32)
            if method == 'turbo-mse2':
                norms = np.linalg.norm(projected, axis=1)
                projected = np.ascontiguousarray(projected / np.where(norms > 0, norms, 1.)[:,None])
            index = fresh; index.train(projected); del projected
            V.save_faiss(model_path, index, faiss.write_index)
            result['models'][method] = {'file': model_path.name, 'sha256': V.sha(model_path), 'dimension': dim,
                'faiss_code_bytes': code_size, 'norm_bytes': extra, 'effective_bytes': code_size + extra,
                'padding_bytes': a.bits//8 - code_size - extra, 'payload_bytes': a.bits//8,
                'adaptation': 'source_zscore_pca_then_seeded_faiss_random_rotation',
                'reconstruction': 'faiss_sa_decode_reverse_rotation_and_source_pca'}
            V.save_result(rp, result); print('DONE fit', method, flush=True)
        for target, (ft, yt, fe, ye) in targets.items():
            key = method + ':' + target
            if key in result['rows']:
                for item in (*result['rows'][key]['cache'].values(), result['rows'][key]['prediction_file']):
                    if not (a.out / item['file']).exists() or V.sha(a.out / item['file']) != item['sha256']: raise ValueError('output changed')
                print('SKIP', key, flush=True); continue
            start = time.time(); print('START', key, flush=True)
            tr, te = V.arr(a.data / ft, d), V.arr(a.data / fe, d)
            ytr, yte = V.labels(a.data / yt, len(tr)), V.labels(a.data / ye, len(te))
            if ytr.min() < 0 or yte.min() < 0 or yte.max() > ytr.max(): raise ValueError('invalid labels')
            train, ct = transform(index, method, tr, mu, sd, center, basis[:, :dim], a.bits, a.out / f'{method}_{target}_train.npz')
            test, ce = transform(index, method, te, mu, sd, center, basis[:, :dim], a.bits, a.out / f'{method}_{target}_test.npz')
            pred = a.out / f'{method}_{target}_preds.npz'
            row = B.evaluate(train, ytr, test, yte, a.seed, a.steps, int(ytr.max())+1, pred)
            row.update(method=method, dataset=target, payload_bits=a.bits, cache={'train':ct, 'test':ce},
                       prediction_file={'file':pred.name,'sha256':V.sha(pred)}, seconds=time.time()-start)
            result['rows'][key] = row; result['complete'] = False; V.save_result(rp,result)
            print('DONE', key, row['top1'], flush=True); del train, test
    result['complete'] = True; V.save_result(rp,result)


if __name__ == '__main__': main()
