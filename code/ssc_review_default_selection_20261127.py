"""Remote-only simultaneous rate selection for the fixed primary SSC recipe."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train_full_ssc import learn
from ssc_residual_transfer import digest
from ssc_review_selection_20261127 import calibration_rows, heads, evaluate, message, bound
from ssc_review_simultaneous_20261127 import simultaneous


class Scores(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[1]


def run(a):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.25)
    d = torch.device('cuda:0')
    a.output.mkdir(exist_ok=False)
    result = {'complete': False, 'recipe': 'default width256 mean+prototype+regularization',
              'runner_sha256': digest(Path(__file__)), 'datasets': {}}
    for dataset, fit_tag, test_tag in [('ImageNet-100', 'train', 'val'),
                                       ('CIFAR-100', 'cifar_train', 'cifar_test')]:
        base = a.output / dataset
        base.mkdir()
        previous = a.run / 'selection' / dataset
        x = torch.as_tensor(np.load(a.data / f'F_{fit_tag}.npy', allow_pickle=False), device=d)
        y = np.load(a.data / f'y_{fit_tag}.npy', allow_pickle=False)
        fit, cal = calibration_rows(y)
        with np.load(previous / 'partitions.npz', allow_pickle=False) as raw:
            if not np.array_equal(fit, raw['fit']) or not np.array_equal(cal, raw['calibration']):
                raise ValueError('Calibration partition changed')
        mean, std = x[fit].mean(0), x[fit].std(0, unbiased=False).clamp_min(1e-6)
        x = (x - mean) / std
        center = x[fit].mean(0)
        x -= center
        labels = torch.as_tensor(y[fit], device=d)
        reference_heads = heads(x[fit], labels, 100, 0)
        torch.save({'heads': {key: model.state_dict() for key, model in reference_heads[0].items()},
                    'head_mean': reference_heads[1], 'head_scale': reference_heads[2],
                    'feature_mean': mean, 'feature_std': std, 'feature_center': center},
                   base / 'reference.pt')
        reference_cal = evaluate(x[cal], y[cal], reference_heads)
        with np.load(previous / 'reference_calibration.npz', allow_pickle=False) as raw:
            if not np.array_equal(reference_cal, raw['scores']):
                raise ValueError('Reference calibration replay failed')
        report = {'complete': False, 'rows': {}, 'selected': None, 'selection_locked': False,
                  'reference_calibration': reference_cal.mean(1).tolist(), 'candidates': [32, 64, 128]}
        candidates, calibration = {}, {}
        for bits in (32, 64, 128):
            trained = learn(x[fit], labels, bits, 'family', seed=0, epochs=60, bs=4096,
                            hidden=256, lam_bal=.1, lr=.005, wd=.0001, dev=d,
                            lam_cov=1., proto_w=1., proto_t=.1).eval()
            model = Scores(trained).eval()
            dummy_basis = torch.empty((768, bits), device=d)
            train, train_wire = message(x[fit], dummy_basis, model)
            code, cal_wire = message(x[cal], dummy_basis, model)
            fitted = heads(train, labels, 100, 0)
            scores = evaluate(code, y[cal], fitted)
            key = f'ssc_default-{bits}'
            calibration[key] = scores.astype('f8')
            report['rows'][str(bits)] = {'calibration': scores.mean(1).tolist()}
            candidates[bits] = (model, fitted, dummy_basis)
            np.savez_compressed(base / f'bits-{bits}_cal.npz', scores=scores,
                                train_wire=train_wire, calibration_wire=cal_wire)
            torch.save({'sender': trained.state_dict(), 'mean': mean, 'std': std, 'center': center,
                        'heads': {key: head.state_dict() for key, head in fitted[0].items()},
                        'head_mean': fitted[1], 'head_scale': fitted[2]},
                       base / f'bits-{bits}.pt')
        limits = simultaneous(reference_cal, calibration, y[cal])
        report['simultaneous'] = limits
        valid = [k for k in (32, 64, 128)
                 if limits['rows'][f'ssc_default-{k}']['within_method_upper95'] <= .01]
        report['selected'] = min(valid) if valid else None
        report['selection_locked'] = True
        report['selection_locked_unix'] = time.time()
        (base / 'decision.json').write_text(json.dumps(report, indent=2) + '\n')
        # No evaluation feature or label is opened before this decision is saved.
        test = torch.as_tensor(np.load(a.data / f'F_{test_tag}.npy', allow_pickle=False), device=d)
        test_y = np.load(a.data / f'y_{test_tag}.npy', allow_pickle=False)
        test = (test - mean) / std - center
        reference = evaluate(test, test_y, reference_heads)
        report['reference_test'] = reference.mean(1).tolist()
        for bits, (model, fitted, basis) in candidates.items():
            code, wire = message(test, basis, model)
            scores = evaluate(code, test_y, fitted)
            report['rows'][str(bits)]['test'] = scores.mean(1).tolist()
            report['rows'][str(bits)]['test_bound'] = bound(reference, scores)
            path = base / f'bits-{bits}_test.npz'
            np.savez_compressed(path, wire=wire, scores=scores, reference=reference)
            report['rows'][str(bits)]['test_sha256'] = digest(path)
            if not np.allclose(scores.mean(1), report['rows'][str(bits)]['test'], atol=1e-12):
                raise ValueError('Test summary changed')
        report['complete'] = True
        result['datasets'][dataset] = report
        (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print('DEFAULT SELECTION', dataset, report['selected'], report['rows'], flush=True)
    result['complete'] = True
    (a.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'data', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    run(p.parse_args())
