"""Source-fitted CPU vector baselines and fixed linear target readout."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import faiss
import numpy as np
import torch
import cvpr_basis_replay as B

TARGETS = {
    'in100': ('F_train.npy', 'y_train.npy', 'F_val.npy', 'y_val.npy'),
    'cifar': ('F_cifar_train.npy', 'y_cifar_train.npy', 'F_cifar_test.npy', 'y_cifar_test.npy'),
    'flowers': ('F_flowers_train.npy', 'y_flowers_train.npy', 'F_flowers_test.npy', 'y_flowers_test.npy'),
    'awa2': ('F_awa2_train.npy', 'y_awa2_train.npy', 'F_awa2_test.npy', 'y_awa2_test.npy'),
}
METHODS = ('pq', 'opq', 'hashing-raw', 'hashing-std', 'itq')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, write):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_npz(path, **arrays):
    atomic(path, lambda f: np.savez(f, **arrays))


def save_result(path, result):
    atomic(path, lambda f: f.write((json.dumps(result, indent=2, sort_keys=True) + '\n').encode()))


def save_faiss(path, obj, write):
    tmp = path.with_name(path.name + '.tmp')
    write(obj, str(tmp))
    os.replace(tmp, path)


def arr(path, dim=None):
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    if x.ndim != 2 or not len(x) or not x.shape[1] or (dim is not None and x.shape[1] != dim) or not np.issubdtype(x.dtype, np.floating):
        raise ValueError(f'invalid features: {path}')
    return x


def labels(path, n):
    y = np.load(path, allow_pickle=False)
    if y.ndim != 1 or len(y) != n or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f'invalid labels: {path}')
    return y.astype(np.int64)


def zscore(x, mean, std):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite features')
    return np.ascontiguousarray((x - mean) / std, dtype=np.float32)


def fit_hash(x, bits, seed, method):
    center = x.mean(0)
    centered = x.astype(np.float64) - center
    cov = centered.T @ centered / max(len(x) - 1, 1)
    del centered
    _, vectors = np.linalg.eigh(cov)
    basis = vectors[:, -bits:][:, ::-1].copy().astype(np.float32)
    if method == 'pca':
        return center, basis, np.eye(bits, dtype=np.float32)
    torch.manual_seed(seed)
    weight = torch.empty((bits, bits), dtype=torch.float32)
    torch.nn.init.orthogonal_(weight)
    rotation = weight.numpy().T.copy()  # nn.Linear forward multiplies by weight.T
    if method == 'itq':
        projected = (x - center) @ basis
        for _ in range(50):
            binary = np.where(projected @ rotation >= 0, 1., -1.).astype(np.float32)
            u, _, vt = np.linalg.svd(projected.T @ binary, full_matrices=False)
            rotation = u @ vt
    return center, basis, rotation


def transform(method, x, mu, sd, model, bits, out, projection=None):
    # Cache in bounded batches; decoded arrays are the actual readout representation.
    n, d = x.shape
    codes = np.empty((n, bits // 8), dtype=np.uint8)
    codec_dim = projection[1].shape[1] if projection is not None else d
    decoded = np.empty((n, codec_dim if method in ('pq', 'opq') else bits), dtype=np.float32)
    for start in range(0, n, 4096):
        raw = np.asarray(x[start:start + 4096], dtype=np.float32)
        if not np.isfinite(raw).all():
            raise ValueError('nonfinite features')
        a = np.ascontiguousarray(raw if method == 'hashing-raw' else (raw - mu) / sd, dtype=np.float32)
        if projection is not None:
            a = np.ascontiguousarray((a - projection[0]) @ projection[1], dtype=np.float32)
        if method in ('pq', 'opq'):
            index, opq = model
            if opq is not None:
                a = opq.apply_py(a)
            code = index.sa_encode(a)
            rec = index.sa_decode(code)
            if opq is not None:
                rec = opq.reverse_transform(rec)
        else:
            center, basis, rotation = model
            signs = (a - center) @ basis @ rotation >= 0
            code = np.packbits(signs, axis=1, bitorder='little')
            rec = np.where(signs, 1., -1.).astype(np.float32)
        codes[start:start + len(a)] = code
        decoded[start:start + len(a)] = rec
    # Codes plus the saved shared decoder reproduce features without duplicating
    # several gigabytes of decoded arrays across experiments.
    save_npz(out, codes=codes, bits=np.int64(bits))
    return decoded, {'file': out.name, 'sha256': sha(out), 'rows': n, 'payload_bytes': int(codes.nbytes),
                     'bytes_per_sample': int(codes.shape[1]), 'file_bytes': out.stat().st_size,
                     'readout_dimension':decoded.shape[1]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=2); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bits', type=int, default=128); p.add_argument('--pq-iters', type=int, default=50)
    p.add_argument('--opq-iters', type=int, default=25); p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--source-pool', choices=('in100', 'in1k'), default='in100')
    p.add_argument('--include-in1k', action='store_true')
    p.add_argument('--codec-dim', type=int, help='source-only PCA dimension before PQ/OPQ')
    a = p.parse_args()
    methods = a.methods.split(',')
    if os.environ.get('CUDA_VISIBLE_DEVICES', ''):
        raise ValueError('CPU only: CUDA_VISIBLE_DEVICES must be absent or empty')
    if min(a.threads, a.bits, a.pq_iters, a.opq_iters, a.steps) < 1 or a.seed < 0 or a.bits % 8:
        p.error('positive settings, nonnegative seed and bits divisible by 8 required')
    if not methods or len(set(methods)) != len(methods) or any(m not in (*METHODS, 'pca') for m in methods):
        p.error('invalid methods')
    if a.codec_dim is not None and (a.codec_dim < 1 or any(m not in ('pq', 'opq') for m in methods)):
        p.error('codec-dim must be positive and is available only for PQ/OPQ')
    torch.set_num_threads(a.threads); torch.set_default_device('cpu'); faiss.omp_set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    targets = dict(TARGETS)
    if a.include_in1k:
        targets['in1k'] = ('F_in1k_train.npy', 'y_in1k_train.npy', 'F_in1k_val.npy', 'y_in1k_val.npy')
    source_file = 'F_train.npy' if a.source_pool == 'in100' else 'F_in1k_train.npy'
    input_files = sorted({f for files in targets.values() for f in files} | {source_file})
    identity = {'files': {f: sha(a.data / f) for f in input_files},
                'code': {Path(x).name: sha(x) for x in (__file__, B.__file__, B.S.__file__)},
                'settings': {'threads': a.threads, 'seed': a.seed, 'bits': a.bits, 'pq_iters': a.pq_iters,
                             'opq_iters': a.opq_iters, 'steps': a.steps, 'methods': methods,
                             'source_pool': a.source_pool, 'source_feature': source_file, 'include_in1k': a.include_in1k,
                             'codec_dim': a.codec_dim},
                'versions': {'faiss': faiss.__version__, 'numpy': np.__version__, 'torch': str(torch.__version__)}}
    result_path = a.out / 'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else {'identity': identity, 'models': {}, 'rows': {}, 'complete': False}
    if result['identity'] != identity:
        raise ValueError('resume identity mismatch; use a new output directory')
    source = np.asarray(arr(a.data / source_file), dtype=np.float32)
    d = source.shape[1]; M = a.bits // 8
    cd = a.codec_dim if a.codec_dim is not None else d
    if a.bits > d or cd > d or cd % M:
        raise ValueError('bits and codec dimension must fit the input; codec dimension must divide into bits/8 segments')
    if len(source) < 256 or not np.isfinite(source).all():
        raise ValueError('source must contain at least 256 finite rows')
    result['calibration']={'feature_file':source_file,'rows':len(source),'dimension':d,
                           'uses_labels':False,'source_pool':a.source_pool}
    mu, sd = source.mean(0), source.std(0) + 1e-8
    norm = a.out / 'source_normalizer.npz'
    if result.get('normalizer_sha256'):
        if not norm.exists() or sha(norm) != result['normalizer_sha256']:
            raise ValueError('normalizer changed')
    else:
        save_npz(norm, mean=mu, std=sd)
        result['normalizer_sha256'] = sha(norm); save_result(result_path, result)
    projection = None
    if a.codec_dim is not None:
        pp = a.out / 'codec_projection.npz'
        if 'projection' in result:
            if not pp.exists() or sha(pp) != result['projection']['sha256']:
                raise ValueError('codec projection changed')
            with np.load(pp, allow_pickle=False) as z:
                projection = (z['center'], z['basis'])
        else:
            center, basis, _ = fit_hash(zscore(source, mu, sd), cd, a.seed, 'pca')
            save_npz(pp, center=center, basis=basis)
            projection = (center, basis)
            result['projection'] = {'file': pp.name, 'sha256': sha(pp), 'input_dimension': d,
                                    'output_dimension': cd, 'fit_rows': len(source), 'uses_labels': False}
            save_result(result_path, result)
    for method in methods:
        model_paths = [a.out / (method + ('.index' if method in ('pq', 'opq') else '.npz'))]
        if method == 'opq': model_paths.append(a.out / 'opq.transform')
        if method in result['models']:
            if any(not p.exists() or sha(p) != result['models'][method][p.name] for p in model_paths):
                raise ValueError('model changed: ' + method)
            if method in ('pq', 'opq'):
                model = (faiss.read_index(str(model_paths[0])), faiss.read_VectorTransform(str(model_paths[1])) if method == 'opq' else None)
            else:
                with np.load(model_paths[0], allow_pickle=False) as z:
                    model = (z['center'], z['basis'], z['rotation'])
            print('RESUME', method, flush=True)
        else:
            print('START fit', method, flush=True); start = time.time()
            x = np.ascontiguousarray(source if method == 'hashing-raw' else zscore(source, mu, sd), dtype=np.float32)
            if projection is not None:
                x = np.ascontiguousarray((x - projection[0]) @ projection[1], dtype=np.float32)
            if method in ('pq', 'opq'):
                opq = None
                if method == 'opq':
                    opq = faiss.OPQMatrix(cd, M)
                    opq.niter = a.opq_iters; opq.niter_pq = 8; opq.niter_pq_0 = 25
                    opq_pq = faiss.ProductQuantizer(cd, M, 8)
                    opq_pq.cp.seed = a.seed
                    opq_pq.cp.max_points_per_centroid = math.ceil(len(x) / 256)
                    opq.pq = opq_pq
                    opq.train(x); x = opq.apply_py(x)
                    save_faiss(model_paths[1], opq, faiss.write_VectorTransform)
                index = faiss.IndexPQ(cd, M, 8)
                index.pq.cp.seed = a.seed; index.pq.cp.niter = a.pq_iters; index.pq.cp.nredo = 2
                index.pq.cp.max_points_per_centroid = math.ceil(len(x) / 256)
                index.train(x)
                save_faiss(model_paths[0], index, faiss.write_index)
                model = (index, opq)
            else:
                model = fit_hash(x, a.bits, a.seed, method)
                save_npz(model_paths[0], center=model[0], basis=model[1], rotation=model[2])
            result['models'][method] = {p.name: sha(p) for p in model_paths}
            save_result(result_path, result)
            print('DONE fit', method, 'seconds', round(time.time() - start, 2), flush=True)
            del x
        for target, files in targets.items():
            key = f'{method}:{target}'
            if key in result['rows']:
                row = result['rows'][key]
                for item in (*row['cache'].values(), row['prediction_file']):
                    if not (a.out / item['file']).exists() or sha(a.out / item['file']) != item['sha256']:
                        raise ValueError('completed output changed: ' + key)
                print('SKIP', key, flush=True); continue
            start = time.time(); print('START', key, flush=True)
            ftr, ytr, fte, yte = files
            tr = arr(a.data / ftr, d); te = arr(a.data / fte, d)
            yt = labels(a.data / ytr, len(tr)); ye = labels(a.data / yte, len(te))
            if yt.min() < 0 or ye.min() < 0 or ye.max() > yt.max():
                raise ValueError('invalid target labels')
            train, train_info = transform(method, tr, mu, sd, model, a.bits, a.out / f'{method}_{target}_train.npz', projection)
            test, test_info = transform(method, te, mu, sd, model, a.bits, a.out / f'{method}_{target}_test.npz', projection)
            pred = a.out / f'{method}_{target}_preds.npz'
            row = B.evaluate(train, yt, test, ye, a.seed, a.steps, int(yt.max()) + 1, pred)
            row.update(method=method, dataset=target, payload_bits=a.bits, codec_dimension=cd,
                       preprocessing='source_zscore_pca' if projection is not None else 'source_zscore_or_raw', seconds=time.time()-start,
                       cache={'train': train_info, 'test': test_info}, prediction_file={'file': pred.name, 'sha256': sha(pred)})
            result['rows'][key] = row; result['complete'] = False; save_result(result_path, result)
            print('DONE', key, 'top1', row['top1'], 'seconds', round(row['seconds'], 2), flush=True)
            del train, test
    result['complete'] = True; save_result(result_path, result)


if __name__ == '__main__':
    main()
