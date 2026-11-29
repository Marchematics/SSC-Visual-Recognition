# SSC: Joint Learned–Sketch Coding

Code for **Joint Learned–Sketch Coding for Reusable Visual Recognition**.
Supervised–sketch coding (SSC) combines a fixed visual sketch with learned binary
bits. Classification and search receivers reuse the stored messages for new categories.

## Setup

Use Python 3.10+ and a CUDA-enabled PyTorch installation on your compute server.

```sh
pip install -r requirements.txt
# Optional feature extraction and quantization baselines
pip install -r requirements-extras.txt
```

## Run

Prepare frozen DINOv2 features as described in [docs/data.md](docs/data.md), then
set `DATA` and `RUN` to absolute server paths. Run training and evaluation on
authorized remote compute with an appropriate scheduler time limit.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export DATA=/path/to/features RUN=/path/to/new-runs
mkdir -p "$RUN"

# Joint learned–sketch coding: fixed class-assignment confirmation
python code/ssc_strengthen_locked_imagenet_20261128.py \
  --data "$DATA" --output "$RUN/joint-case-0" --case 0

# Source-category binary coding
python code/ssc_strengthen_smooth_20261128.py \
  --data "$DATA" --output "$RUN/source-ssc"
```

Use cases `0`, `1`, and `2` with separate output directories for the joint study.
See [docs/reproduction.md](docs/reproduction.md) for baseline and CIFAR entry points.

## Layout

- `code/`: encoders, training, receivers, search, baselines, and replay checks.
- `docs/`: input conventions and entry points.
- `SOURCE_MANIFEST.json`: release source hashes.
- `scripts/check_release.py`: syntax and release-content checks; executes no research code.

Datasets, weights, feature caches, generated results, and paper PDFs stay outside
this repository. Third-party attribution is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
