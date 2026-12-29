# Hydra Configuration

Use this guide when locating or changing Hydra configuration. The README files
below are the concise reference for each configuration concern.

A primary config chosen from a group, such as
`--config-name acquisition/atrw_reid_train`, lands under that group's name:
read `cfg.acquisition.*`, not the root. Config group and file names are also
the Cloud Storage folder names; see [Bucket layout](bucket-layout.md).

- [Configuration](../../feral-vision/conf/README.md) — overall configuration and Run Recipe selection.
- [Acquisition](../../feral-vision/conf/acquisition/README.md) — Data-workflow source files, archives, and converters.
- [Augmentation](../../feral-vision/conf/augmentation/README.md) — augmentation variants and composition.
- [Conversion](../../feral-vision/conf/conversion/README.md) — image formats that the built-in loader can read.
- [Data](../../feral-vision/conf/data/README.md) — dataset and data-source configuration.
- [Inference](../../feral-vision/conf/inference/README.md) — inference-time configuration.
- [Model](../../feral-vision/conf/model/README.md) — model selection and model configuration.
- [Run Recipes](../../feral-vision/conf/runs/README.md) — complete Hydra entrypoints.
- [Tracking](../../feral-vision/conf/tracking/README.md) — experiment-tracking configuration.
- [Training](../../feral-vision/conf/train/README.md) — training configuration.
- [Loss functions](../../feral-vision/conf/train/loss_fn/README.md) — loss-function variants.
- [Optimizers](../../feral-vision/conf/train/optim/README.md) — optimizer variants.
- [Schedulers](../../feral-vision/conf/train/scheduler/README.md) — learning-rate scheduler variants.
