# Inputs

The encoder consumes frozen, 768-dimensional CLS features from
`vit_base_patch14_dinov2.lvd142m`. Features use NumPy float32 arrays; label arrays
contain integer class IDs from 0 to 99. Keep images, weights, feature arrays,
and generated archives on the compute server.

## ImageNet-100

The source-category and joint ImageNet entry points read:

| File | Rows | Columns |
| --- | ---: | ---: |
| `F_train.npy` | 126,689 | 768 |
| `y_train.npy` | 126,689 | — |
| `F_val.npy` | 5,000 | 768 |
| `y_val.npy` | 5,000 | — |

The recorded input uses the CMC ImageNet-100 class subset from
`clane9/imagenet-100`, with labels in the mirror's class-index order. The
extractor `code/ssc_review_imagenet_inputs_20261127.py` records dataset revision,
shard hashes, row identity, and backbone identity. Its transform converts to RGB,
resizes to 256 × 256 with bicubic interpolation, center-crops to 224 × 224,
and applies ImageNet mean/standard-deviation normalization.

## CIFAR-100

`code/ssc_review_cifar_inputs_20261127.py` extracts features from the official
CIFAR-100 Python files and checks their hashes. The public confirmation runner
expects `F_raw_train.npy`, `y_train.npy`, `F_raw_test.npy`, and `y_test.npy` in
one input directory. It uses the official 50,000/10,000 train/test split.

Historical multi-dataset readers use `F_cifar_train.npy`, `y_cifar_train.npy`,
`F_cifar_test.npy`, and `y_cifar_test.npy`. Use the naming convention required by
the selected entry point and preserve its extraction settings and row order.

Class partitions and source-only normalization are constructed by the runners.
Some replay scripts consume a previous run's `partition.json`, checkpoints, and
packed messages; retain the corresponding complete server-side run directory.
