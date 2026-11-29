"""Remote-only width-2048 LLC control with 120 total encoder epochs."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ssc_residual_transfer import binary, digest
from ssc_receiver_replay import retrieval
from ssc_review_controls_20261127 import Projection, fit_llc
from ssc_struct_train import load_full, preprocess_pair, probes_tv


@torch.no_grad()
def encode(model, x, bits):
    signs = torch.cat([binary(model(batch)) for batch in x.split(8192)]).cpu().numpy()
    wire = np.packbits(signs > 0, axis=1)
    restored = np.unpackbits(wire, axis=1).astype('f4') * 2 - 1
    if signs.shape[1] != bits or not np.array_equal(signs, restored):
        raise ValueError('LLC packing mismatch')
    return restored, wire


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.15)
    d = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    start = time.time()
    result = {'complete': False, 'seed': a.seed, 'width': 2048, 'stage_epochs': 60,
              'stages': 2, 'learning_rate': .003, 'weight_decay': .0001,
              'batch_size': 4096, 'receiver_steps': 1000, 'rows': {},
              'runner_sha256': digest(Path(__file__)),
              'input_hashes': {tag: [digest(a.data / f'{prefix}_{tag}.npy') for prefix in ('F', 'y')]
                               for tag in ('train', 'val')}}
    x, y, v, vy = load_full(str(a.data))
    x, v = preprocess_pair(x, v)
    tx, tv = [torch.as_tensor(z, device=d) for z in (x, v)]
    ty = torch.as_tensor(y, device=d)
    for bits in (16, 32, 64, 128):
        begun = time.time()
        torch.manual_seed(a.seed)
        model = Projection(768, bits, width=2048).to(d)
        model, codebook = fit_llc(tx, ty, 100, bits, a.seed, 60, model=model)
        train, tw = encode(model, tx, bits)
        test, vw = encode(model, tv, bits)
        training_seconds = time.time() - begun
        # Unmodified canonical CPU probes keep initialization, episode sampling,
        # normalization, tie behavior and all five readout budgets identical.
        scores = probes_tv(train, y, test, vy, steps=1000, seed=a.seed)
        ap, recall = retrieval(torch.as_tensor(test, device=d), vy)
        artifact = a.output / f'bits-{bits}.npz'
        np.savez_compressed(artifact, train_wire=tw, eval_wire=vw, ap=ap, recall=recall)
        torch.save({'model': model.state_dict(), 'class_codes': codebook},
                   a.output / f'bits-{bits}.pt')
        result['rows'][str(bits)] = {'scores': scores, 'map': float(ap.mean()),
                                     'recall': recall.mean(0).tolist(),
                                     'training_seconds': training_seconds,
                                     'artifact_sha256': digest(artifact),
                                     'bytes_per_message': bits // 8}
        (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('BENCHMARK', a.seed, bits, result['rows'][str(bits)], flush=True)
    result.update(complete=True, elapsed_seconds=time.time() - start)
    (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--seed', type=int, required=True, choices=[0, 1, 2])
    run(p.parse_args())
