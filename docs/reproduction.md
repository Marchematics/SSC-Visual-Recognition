# Entry points

Run research commands on authorized remote compute. Set the GPU, CPU/thread and
memory limits to match your allocation, and set a scheduler hard wall-time.
Each run writes to a new output directory. Input conventions are in
[data.md](data.md).

## Joint learned–sketch coding

`ssc_review_prospective_20261127.py` defines the joint encoder.
`ssc_review_paired_geometry_20261127.py` implements paired training, packed
messages, weighted Hamming search, and fresh receivers.
`ssc_strengthen_initialization_20261128.py` implements the feature-interpolation
recipe and source-only proxy selection.

The standalone confirmation constructs its own class partitions and compares
joint SSC, masked-sketch training, ITQ, augmented LLC, and full-dimensional OPQ.
It uses a 128-bit message with 96 sketch bits and 32 learned bits. Run all three
class/fit cases separately:

```sh
for case in 0 1 2; do
  python code/ssc_strengthen_locked_imagenet_20261128.py \
    --data "$DATA" --output "$RUN/joint-case-$case" --case "$case"
done
```

The runner saves checkpoints, messages, predictions, and per-query scores. It
reloads checkpoints and replays each method before accepting the result row.

## Source-category benchmark

```sh
python code/ssc_strengthen_smooth_20261128.py \
  --data "$DATA" --output "$RUN/source-ssc"
python code/ssc_strengthen_mix_20261128.py \
  --data "$DATA" --output "$RUN/source-llc-mix"
for seed in 0 1 2; do
  python code/ssc_llc_wide_20261128.py \
    --data "$DATA" --seed "$seed" --output "$RUN/source-llc-$seed"
done
```

These source-category encoders use width 2,048 and 120 epochs. The joint archive
encoder uses width 1,024 and 60 epochs; keep the two study configurations separate.

## CIFAR fixed-allocation confirmation

Set `PUBLIC` to the public extractor's CIFAR feature directory. Set
`AUTHORIZED_DEADLINE_UTC` to a future, timezone-aware ISO8601 end time within your
allocation. The adapter also needs the scheduler's external hard stop.

```sh
python code/run_locked_confirmation.py --experiment locked --data "$PUBLIC" \
  --output "$RUN/cifar-locked" --deadline-utc "$AUTHORIZED_DEADLINE_UTC"
python code/run_locked_confirmation.py --experiment full-opq --data "$PUBLIC" \
  --output "$RUN/cifar-full-opq" --deadline-utc "$AUTHORIZED_DEADLINE_UTC"
```

`confirmation_source_manifest.json` preserves the source hashes checked by the
adapter. It updates the historical deadline in memory. Other scripts with dated
deadlines document their original runs; inspect their prerequisites before reuse.

## Paths and checks

Legacy shared helpers use `SSC_DATA_DIR` (default `data/icm/ssc`) and
`SSC_RESULTS_DIR` (default `results/icm`). Modern runners accept explicit
`--data` and `--output` arguments. The scalar replay utility accepts `--root`
for an existing experiment tree.

The `test_*.py` files exercise research algorithms and belong on remote compute.
For source-only release validation, use:

```sh
python scripts/check_release.py
```

This command parses/compiles source text and checks file hashes and packaging.
It imports no research modules and runs no training, inference, or evaluation.
