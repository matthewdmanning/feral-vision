# Ultralytics YOLO model families

Reference for choosing an Ultralytics model config in `feral-vision/conf/model/`.
Every fact here comes from the official Ultralytics docs or the architecture YAMLs
installed with the pinned `ultralytics==8.4.184`; each section links its pages.
Docs text and benchmark tables were read from the Ultralytics docs source at
commit `615b394` (2026-12-28). The YOLOv8 architecture YAMLs are the same in
8.4.184 apart from comments.

Benchmarks below are from the model pages, which all use batch 1 on 8 AMD EPYC
9655 cores (ONNX Runtime, FP32) and an NVIDIA RTX PRO 6000 (TensorRT, FP16).
The pixel size is the size the docs benchmarked at, not a stated requirement.

## Choosing a family

The [models index](https://docs.ultralytics.com/models/) says what each family is for:

| Family | Tasks with pretrained weights | Ultralytics says to choose it for |
| --- | --- | --- |
| YOLO26 | Detect, Segment, Semantic, Depth, Classify, Pose, OBB | "New projects: optional NMS-free inference, edge-optimized deployment, and the widest task coverage" |
| YOLO11 | Detect, Segment, Classify, Pose, OBB | "Stable production workloads, with pretrained checkpoints for every task it supports" |
| YOLOv8 | Detect, Segment, Classify, Pose, OBB | "Existing YOLOv8 pipelines and established third-party integrations" |
| RT-DETR | Detect | "Baidu's real-time DETR detector: a convolutional backbone with a hybrid transformer encoder" |

COCO detection, smallest and largest sizes (model pages):

| Model | mAP50-95 | CPU ms | GPU ms | Params (M) | FLOPs (B) |
| --- | --- | --- | --- | --- | --- |
| YOLOv8n | 37.3 | 9.54 | 0.328 | 3.2 | 8.7 |
| YOLO11n | 39.5 | 8.66 | 0.399 | 2.6 | 6.5 |
| YOLO26n | 40.9 (40.1 NMS-free) | 5.49 | 0.447 | 2.4 | 5.5 |
| YOLOv8x | 53.9 | 164.01 | 1.744 | 68.2 | 257.8 |
| YOLO11x | 54.7 | 127.95 | 1.854 | 56.9 | 195.3 |
| YOLO26x | 57.5 (56.9 NMS-free) | 125.82 | 1.859 | 55.7 | 194.4 |

YOLO26's GPU latency excludes NMS for the default head.

## YOLOv8

Docs: [YOLOv8](https://docs.ultralytics.com/models/yolov8/). Released January 10, 2023.
Configs: `yolov8{n,s,m,l,x}`, `-seg`, `-cls`, `-pose`, `-obb`, `yolov8x-pose-p6`,
and the architecture variants below.

Strengths:

- The most downloaded Ultralytics YOLO version on Hugging Face in the month
  before late November 2026: 81,218, against 36,405 for YOLO11 and 32,491 for
  YOLO26 (model pages, read Nov 25 to Dec 17, 2026).
- The models index names it for existing pipelines and established third-party
  integrations.
- Pretrained weights for five tasks at five sizes, plus Open Images V7 detection
  weights (600 classes) and a 1280-pixel pose model, `yolov8x-pose-p6`
  (71.6 pose mAP50-95, the highest in the YOLOv8 pose table).
- The widest set of shipped architecture variants (next section).

Weaknesses:

- "For new projects, Ultralytics recommends YOLO26" (YOLOv8 page).
- Lower accuracy for its size and compute than YOLO11 and YOLO26 at every
  detection size; for example, YOLO11m has "22% fewer parameters than YOLOv8m"
  with higher COCO mAP (YOLO11 page).
- Needs NMS after the head; it has no NMS-free mode.
- `yolov8x-pose-p6` costs 99.1 M parameters and 1,066.4 B FLOPs at 1280 pixels.
- The Open Images checkpoints have no matching architecture YAML, so the repo's
  model inspector cannot read their channels; they have no config.

### YOLOv8 architecture variants

These ship as YAMLs in `ultralytics/cfg/models/v8/`. None has published weights,
so a config built from one starts from random weights (`weights: null`). The
[model YAML guide](https://docs.ultralytics.com/guides/model-yaml-config/) shows
how to load standard weights into a changed architecture by layer name and shape.

| Variant | What changes (YAML header) | Note from the docs |
| --- | --- | --- |
| `yolov8*-p2` | Adds a P2/4 output to P3-P5 | The [YOLO26 page](https://docs.ultralytics.com/models/yolo26/) calls a P2 head a "small-object" head |
| `yolov8*-p6`, `-seg-p6`, `-pose-p6` | Adds a P6/64 output | The YOLO26 page calls a P6 head a "large-input" head |
| `yolov8*-ghost`, `-ghost-p2`, `-ghost-p6` | Ghost convolutions | YAML comments: `yolov8n-ghost` 1.87 M parameters and 5.8 GFLOPs, against 3.16 M and 8.9 for `yolov8n` |
| `yolov8-cls-resnet50`, `-resnet101` | ResNet backbone for classification | The ResNet layers take no width scaling, so one config per backbone |
| `yolov8*-rtdetr` | RT-DETR decoder head on the YOLOv8 backbone | Built with `ultralytics.RTDETR`; see [RT-DETR](https://docs.ultralytics.com/models/rtdetr/) |

The repo's inspector records no default input size for P6 models: the default
640 is for P3-P5 models, and the docs list `yolov8x-pose-p6` at 1280.

## YOLO11

Docs: [YOLO11](https://docs.ultralytics.com/models/yolo11/). Released September 27, 2024.
Configs: every size of detect, segment, classify, pose and OBB.

Strengths:

- "Greater Accuracy with Fewer Parameters": YOLO11m beats YOLOv8m's COCO mAP with
  22% fewer parameters.
- Pretrained checkpoints for every task it supports; the models index names it
  for stable production workloads.
- The repo's existing detection, segmentation and classification recipes already
  use YOLO11 (`yolo11n_binary`, `yolo11n_cls`).

Weaknesses:

- No NMS-free mode: YOLO26 is the one that "adds end-to-end NMS-free inference
  and optimized edge deployment" (YOLO11 page).
- YOLO26n has "37% lower CPU latency" than YOLO11n (YOLO26 page).
- No semantic segmentation or depth models.

## YOLO26

Docs: [YOLO26](https://docs.ultralytics.com/models/yolo26/). The latest released
Ultralytics YOLO model (models index).
Configs: every size of detect, segment, classify, pose, OBB, semantic and depth.

Strengths:

- The highest COCO detection mAP of the three families at each size in the docs
  tables, with the lowest CPU latency at nano size.
- Optional end-to-end inference with `nms=False`; DFL-free regression and a
  lighter detection head simplify export.
- Seven tasks, including semantic segmentation and depth, which YOLOv8 and
  YOLO11 lack.
- The paper reports up to +2.5 box AP and +3.7 mask AP on COCO segmentation,
  +7.2 AP on COCO pose and +3.4 mAP on DOTA-v1.0 OBB over YOLO11.
- Quantization-aware training (`quantize=8`) for INT8 ONNX and TensorRT exports.

Weaknesses:

- The NMS-free head trades accuracy for it: 40.1 against 40.9 mAP at nano, and
  56.9 against 57.5 at x. "The default one-to-many path uses NMS for accuracy."
- The newest family, so it has the shortest record of third-party integrations
  (the models index names YOLOv8 for those).
- P2 and P6 variants ship as YAMLs only, with no weights.

## Repo notes

- The repo's `CVTask` has no OBB or depth task, so those configs carry no
  `cv_task` in the model registry.
- Each config's `details.read_from` lists the model and task docs pages that its
  architecture YAML names. Size facts are recorded only where the inspector reads
  them; see [Configuration](../agents/configuration.md).
