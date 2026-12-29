# Image input requirements for common still-image models

Reference for what an image must be before a model, its preprocessing, or this
repository's loader can use it: file format, channels and their order, bit
depth and value range, size, and EXIF orientation. It covers common still-image
models (classification, detection, segmentation, pose, OBB, re-ID backbones)
and infrared (IR) trail camera images.

Every rule links its source. Library sources are pinned to the versions in
`uv.lock` (TorchVision 0.27.1, Ultralytics 8.4.184, Transformers 5.20.2,
Albumentations 2.0.8, OpenCV 4.13.0, Pillow 13.0.0) and were read on
2026-12-29. timm and DINOv2 are not dependencies; their pinned sources are named
where used. **Not stated** means the source has no rule for it: record nothing
and do not guess a value. **Tested** means that no source states it, but it was
run on 2026-12-29 with the pinned versions. Most tests read image files. Three size
claims, for DETR, DINOv2 and RT-DETR in Transformers, come from earlier runs with
random weights. Do not repeat them: building and running models costs too much.
Many links go to a provider's code rather than its written docs.
[Claims without a source](#claims-without-a-source) lists every such claim.

## Rules that decide most cases

1. **A model takes a tensor, not a file.** The file format only matters to the
   reader. Each reader has its own format list and its own channel order
   ([Readers](#readers-and-file-formats)).
2. **Channel count is fixed by the model's first layer.** A pretrained RGB
   model takes 3 channels. Ultralytics and timm can rebuild the first layer for
   another count ([Channels](#channels-and-channel-order)).
3. **Every 3-channel model here takes RGB floats.** OpenCV and Ultralytics load BGR, and
   Ultralytics flips to RGB before the model. The value range and
   normalization differ by family ([Value range](#bit-depth-value-range-and-normalization)).
4. **16-bit images often become 8-bit while loading.** Ultralytics keeps the
   high byte. Transformers' `load_image` instead clips every value above 255 to
   255, which ruins a 16-bit image. TorchVision keeps 16-bit PNG, and OpenCV
   keeps 16 bits with `IMREAD_ANYDEPTH` or `IMREAD_UNCHANGED`. Most
   Albumentations transforms document only `uint8` and `float32`.
5. **Size rules come from the architecture, not the file.** YOLO needs
   multiples of its largest stride (32, or 64 for P6 models), many ViT-style models
   need the trained size unless position embeddings are interpolated. Among
   TorchVision classifiers, only ViT states a fixed size, but the weights of each
   state a smallest one. R-CNN detectors take any size ([Size](#input-size-rules)).

## Readers and file formats

| Reader | Formats it decodes | Channel order | Bit depth kept | EXIF orientation |
| --- | --- | --- | --- | --- |
| TorchVision `decode_image` / `read_image` ([source][tv-decode]) | JPEG, PNG, GIF, WebP. AVIF and HEIC need `decode_avif` / `decode_heic` and the `torchvision-extra-decoders` package ([source][tv-avif]) | RGB | 16-bit PNG returns `uint16`, as does `decode_avif` above 8 bits; most others `uint8` | Off by default; `apply_exif_orientation=True` works for JPEG and PNG |
| OpenCV `imread` ([header][cv-flags]) | BMP, JPEG, PNG, WebP, AVIF, TIFF and others, by build ([list][cv-formats]) | **BGR** ([note][cv-bgr]) | 8-bit unless `IMREAD_ANYDEPTH` or `IMREAD_UNCHANGED` ([flags][cv-flags]) | Applied, unless `IMREAD_IGNORE_ORIENTATION` or `IMREAD_UNCHANGED` ([flags][cv-flags], [note][cv-exif]). TIFF and AVIF differ: see [EXIF orientation](#exif-orientation) |
| Ultralytics `imread` ([source][ul-imread]) | `IMG_FORMATS`: avif, bmp, dng, heic, heif, jp2, jpeg, jpg, mpo, png, tif, tiff, webp ([list][ul-formats]) | **BGR** | Cuts 16-bit to the high byte, unless the flag includes `IMREAD_ANYDEPTH`; `IMREAD_UNCHANGED` still cuts | AVIF/HEIC/HEIF go through Pillow with `exif_transpose`; others follow OpenCV |
| Pillow `Image.open` ([modes][pil-modes]) | Many; modes include `L`, `P`, `RGB`, `RGBA`, `CMYK`, `I;16` | RGB | Mode-dependent (`I;16` is 16-bit) | TIFF: applied on load ([source][pil-tiff]). Others: only with `ImageOps.exif_transpose` ([source][pil-exif]) |
| Transformers `load_image` ([source][hf-load]) | What Pillow opens | RGB | Converts to `RGB` (8-bit); 16-bit gray is clipped at 255 (tested; Ultralytics [notes the same][ul-predict-pil] of Pillow) | Applies `exif_transpose` |

Format-specific behavior:

- **GIF, WebP:** TorchVision ignores `ImageReadMode.GRAY` for them; gray modes
  work only for PNG and JPEG ([source][tv-mode]).
- **Multi-page TIFF:** Ultralytics stacks same-size gray pages as channels, and
  keeps every band of a color TIFF, only with `IMREAD_UNCHANGED`. Other flags
  read the first page ([source][ul-imread]). Ultralytics' multispectral example
  stores pages in `(channel, height, width)` order and requires `uint8`
  ([docs][ul-multispectral]).
- **Very small images:** Ultralytics rejects images under 10 pixels on a side
  when it verifies a dataset ([source][ul-minsize]).
- **CMYK, palette (`P`), transparency:** no family in this document documents
  them as model input. TorchVision's `RGB` and `GRAY` modes convert CMYK JPEG,
  palette PNG and RGBA PNG to 3 and 1 channels (tested). Pillow's
  `convert("RGB")` or `convert("L")` produces a mode the models take. `L` uses
  `L = R * 299/1000 + G * 587/1000 + B * 114/1000` ([source][pil-luma]).

## Channels and channel order

| Family | Channels accepted | Order the model expects | Changing the count |
| --- | --- | --- | --- |
| Ultralytics YOLO detect, segment, pose, OBB | Dataset YAML `channels`, default 3 ([source][ul-channels-default]); 1 reads gray, 3 reads color, others read unchanged ([source][ul-cv2flag]) | RGB, after a BGR-to-RGB flip of 3-channel images ([train][ul-format], [predict][ul-predict-pre]) | `channels: 1` trains RGB data as gray ([docs][ul-gray]). Pretrained weights load into a first layer of another width: filters are reused, and summed for 1 channel ([source][ul-load]) |
| Ultralytics YOLO classify | 3: images are read BGR and converted to RGB PIL ([source][ul-cls-read]) | RGB | Not stated |
| TorchVision classifiers, detectors, segmenters | 3: every bundled weight's normalization has three means ([presets][tv-presets-cls], [R-CNN][tv-frcnn-mean]) | RGB | Not stated |
| Transformers image processors | 1 or 3, and the channel axis first or last ([source][hf-channels]) | RGB | The model checks `pixel_values` against `config.num_channels` and raises on a mismatch ([ViT][hf-vit-channels]) |
| timm models | `in_chans`, default 3 ([source][timm-vit]) | RGB: its dataset reader converts to `RGB` by default ([source][timm-rgb]) | `adapt_input_conv` repeats and rescales the pretrained first-layer filters, or sums them for 1 channel ([source][timm-adapt]) |

- Ambiguous shapes: Transformers assumes channels first when both the first
  and last axis are 1 or 3, and logs a warning. Pass `input_data_format` to
  avoid that ([source][hf-channels]).
- Ultralytics `predict` takes PIL images as RGB, NumPy arrays as BGR `uint8`,
  and tensors as RGB `float32` in 0 to 1 ([docs][ul-predict-sources]).

## Bit depth, value range, and normalization

| Family | dtype and range at the model | Normalization |
| --- | --- | --- |
| Ultralytics YOLO detect, segment, pose, OBB | `float32` (or `float16`) in 0 to 1: `uint8` divided by 255 ([train][ul-train-255], [predict][ul-predict-pre]) | None |
| Ultralytics YOLO classify | 0 to 1 from `ToTensor` | `DEFAULT_MEAN = (0, 0, 0)`, `DEFAULT_STD = (1, 1, 1)` ([source][ul-cls-mean], [transforms][ul-cls-tf]) |
| TorchVision classification and segmentation weights | `convert_image_dtype` to float in 0 to 1 | The preset default is ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` ([source][tv-presets-cls], [segmentation][tv-presets-seg]). Weights can replace it: `EfficientNet_V2_L_Weights` uses 0.5 and 0.5 ([source][tv-effnet-v2l-norm]), and `VGG16_Weights.IMAGENET1K_FEATURES` uses mean `(0.48235, 0.45882, 0.40784)`, std 1/255 ([source][tv-vgg-norm]). Read `transforms()` of the weights |
| TorchVision R-CNN and RetinaNet detectors | Float in 0 to 1; integer tensors raise `TypeError` ([source][tv-rcnn-float]) | The model normalizes with ImageNet mean and std ([source][tv-frcnn-mean]) |
| TorchVision SSD, SSDlite | As for R-CNN: the same transform checks the type | Inside the model. `ssd300_vgg16`: mean `(0.48235, 0.45882, 0.40784)`, std 1/255 ([source][tv-ssd-norm]). `ssdlite320_mobilenet_v3_large`: 0.5 and 0.5 ([source][tv-ssdlite-norm]) |
| Transformers ViT | `rescale_factor = 1/255` ([source][hf-rescale]) | `[0.5, 0.5, 0.5]` / `[0.5, 0.5, 0.5]` ([processor][hf-vit-proc], [constants][hf-constants]) |
| Transformers DETR | 1/255 | ImageNet mean and std ([source][hf-detr-proc]) |
| Transformers RT-DETR | 1/255 | `do_normalize = False` ([source][hf-rtdetr-proc]) |
| DINOv2 (official) | 0 to 1 | ImageNet mean and std ([source][dino-eval]) |
| Albumentations transforms | Pixel transforms (except `AdditiveNoise`, which lists no types), resize and pad document `uint8`, `float32` ([example][alb-types], [resize][alb-resize], [pad][alb-pad]). `ToFloat` also documents `uint16` and `uint32` ([source][alb-tofloat]) | `Normalize` assumes `max_pixel_value = 255` by default ([source][alb-normalize]) |

Higher bit depths:

- TorchVision returns `uint16` for 16-bit PNG and recommends `to_dtype(...,
  scale=True)` after decoding, because PyTorch's `uint16` support is limited
  ([source][tv-decode]).
- Ultralytics cuts 16-bit images to 8 bits in `imread` and in its PIL and
  NumPy prediction paths ([imread][ul-imread], [predict][ul-predict-pil]).
- The `1/255` factors above fit 0 to 255 input. A 16-bit image passed to them
  unchanged is not scaled to 0 to 1. This follows from the factor; no source
  states it as a rule.
- Albumentations' `ToFloat` documents `uint16` and divides it by 65535
  ([source][alb-tofloat]). Its resize and pad transforms do not list `uint16`,
  and their behavior on it is not stated.

## Input size rules

| Family | Size rule | Default size | Resize method |
| --- | --- | --- | --- |
| Ultralytics YOLO detect, segment, pose, OBB | Each side a multiple of the max stride (32, or 64 for P6 models); other values are rounded **up** with a warning ([source][ul-checkimgsz]). Training takes one integer; predict and export take `[h, w]` ([docs][ul-predict-rect]). Tensor input to `predict` must already be a stride multiple or it raises ([source][ul-tensor]) | `imgsz: 640` ([default.yaml][ul-default]). The published OBB weights use 1024 ([YOLO26][ul-obb-size], [YOLO11][ul-obb-size-11], [YOLOv8][ul-obb-size-v8]). The header of each architecture YAML states the strides ([example][ul-obb-yaml]) | Letterbox: aspect kept, padded with value 114 ([source][ul-letterbox]); `predict` pads only to the next stride multiple when `rect=True` ([docs][ul-predict-rect]) |
| Ultralytics RT-DETR | Same `imgsz` rounding | 640 | Stretched to the full `imgsz`, no padding ([docs][ul-predict-rect]) |
| Ultralytics YOLO classify | The model has stride 1, so no constraint ([source][ul-cls-stride]). Ultralytics' trainer still rounds `imgsz` up to a multiple of 32 ([source][ul-train-stride]) | 224 for training ([source][ul-cls-default]) | Training: random resized crop. Validation and inference: resize, then center crop to a square ([docs][ul-cls-crop]) |
| TorchVision ViT | **Fixed**: height and width must equal `image_size` ([source][tv-vit-fixed]). Pretrained weights need new position embeddings for another resolution ([docstring][tv-vit-interp]). `image_size` must be a multiple of the patch size ([source][tv-vit-patch]) | 224 for the `IMAGENET1K_V1` weights; 384 to 518 for the `SWAG_E2E` weights; 224 for `SWAG_LINEAR` ([source][tv-vit-weights]) | Weights' `ImageClassification` preset |
| TorchVision Swin | Pads internally to the window size, to fit other sizes ([source][tv-swin-pad]). Smallest size that the weights state: 224 for Swin, 256 for Swin V2 ([V1][tv-swin-min], [V2][tv-swin2-min]) | Weights' preset | Weights' preset |
| TorchVision MaxViT | Not stated that other sizes fail. Smallest size that the weights state: 224 ([source][tv-maxvit-min]) | Weights' preset | Weights' preset |
| TorchVision CNN classifiers (ResNet, EfficientNet) | No fixed size: global average pooling ([ResNet][tv-resnet-pool], [EfficientNet][tv-effnet-pool]). The weights state a [smallest size](#smallest-size-of-torchvision-weights) | Per weight: ResNet-18 V1 crops 224 ([source][tv-resnet-crop]); EfficientNet B0 to B7 crop 224 to 600 ([source][tv-effnet-crop]) | Resize to `resize_size`, center crop to `crop_size` ([preset][tv-presets-cls]) |
| TorchVision R-CNN, RetinaNet | Any size; images in one batch may differ ([source][tv-frcnn-input]) | `min_size=800`, `max_size=1333` ([Faster R-CNN][tv-frcnn-size], [RetinaNet][tv-retina-size]). `fasterrcnn_mobilenet_v3_large_320_fpn` uses 320 and 640 ([source][tv-frcnn-320]). Keypoint R-CNN has six `min_size` values, 640 to 800 ([source][tv-keypoint-size]) | Resized inside the model, then padded to a multiple of `size_divisible=32` ([source][tv-size-divisible]) |
| TorchVision SSD, SSDlite | Any size; images are resized to one fixed size ([docs][tv-ssd-size]) | 300 for `ssd300_vgg16`, by its name; 320 for `ssdlite320_mobilenet_v3_large` ([docs][tv-ssdlite-size]) | Resized inside the model |
| TorchVision DeepLabV3 | No fixed size stated. Smallest size that the weights state: 1 ([source][tv-deeplab-min]) | `resize_size=520` ([source][tv-deeplab]) | Weights' `SemanticSegmentation` preset |
| Transformers ViT | Must match `config.image_size` unless `interpolate_pos_encoding=True` ([docs][hf-vit-doc], [source][hf-vit-size]) | `224 x 224` ([source][hf-vit-proc]) | Processor resizes |
| Transformers DeiT, Hiera, I-JEPA | As ViT: the docs say that higher resolutions need `interpolate_pos_encoding=True` ([DeiT][hf-deit-doc], [Hiera][hf-hiera-doc], [I-JEPA][hf-ijepa-doc]) | `config.image_size` | Processor resizes |
| Transformers CLIP, SigLIP, LeViT, PVT | Not stated that other sizes fail | `config.image_size` | Processor resizes |
| Transformers DINOv2 | Position embeddings are interpolated to the input size ([source][hf-dino-interp]). Sides that are not a multiple of 14 run without an error (230 x 250 tested) | Small, base, large and giant: resize the short side to 256, crop 224 ([base][hf-dino-pre]); the model's own `image_size` is 518 ([config][hf-dino-cfg]) | Resize, center crop |
| DINOv2 (official) | Each side a multiple of the patch size, 14 ([source][dino-patch], [default][dino-backbone]) | Resize 256, crop 224 for evaluation ([source][dino-eval]) | Resize, center crop |
| Transformers DETR | Not stated; 333 x 517 ran (tested) | `shortest_edge: 800`, `longest_edge: 1333`, `do_pad = True` ([source][hf-detr-proc]); `detr-resnet-50` uses the same size ([config][hf-detr-pre]) | Aspect kept, then padded |
| Transformers RT-DETR | No doc states a rule. In practice each side is a multiple of 32: the encoder doubles a stride-32 map and joins it to the stride-16 map ([source][hf-rtdetr-fpn]). 650 fails and 320 x 416 runs (tested) | `640 x 640`, `do_pad = False` ([source][hf-rtdetr-proc]); `rtdetr_r50vd` uses the same ([config][hf-rtdetr-pre], read at revision `df939e6`) | Stretched |
| timm ViT-style models | `strict_img_size=True` by default: must equal the model size; when off, each side a multiple of the patch size, unless `dynamic_img_pad=True` pads the image ([source][timm-patch]) | Model's `pretrained_cfg` | `resolve_data_config` ([source][timm-config]) |

### Smallest size of TorchVision weights

`meta["min_size"]` of the weights states the smallest height and width. The model
inspector records it as `min_input_size`, and preflight blocks a smaller image.

| Weights | Smallest side in pixels |
| --- | --- |
| ResNet, EfficientNet B0 to B7 | 1 ([ResNet][tv-resnet-min], [EfficientNet][tv-effnet-min]) |
| GoogLeNet | 15 ([source][tv-googlenet-min]) |
| SqueezeNet | 21 for 1.0, 17 for 1.1 ([1.0][tv-squeeze10-min], [1.1][tv-squeeze11-min]) |
| DenseNet | 29 ([source][tv-densenet-min]) |
| ConvNeXt, VGG | 32 ([ConvNeXt][tv-convnext-min], [VGG][tv-vgg-min]) |
| EfficientNetV2 | 33 ([source][tv-effnet-v2-min]) |
| AlexNet | 63 ([source][tv-alexnet-min]) |
| Inception V3 | 75 ([source][tv-inception-min]) |

For other weights, read `meta["min_size"]`.

## EXIF orientation

A camera can save a rotated image with an EXIF tag that says how to turn it
upright. Readers differ:

- TorchVision does not apply it unless asked ([source][tv-decode]).
- OpenCV applies it, except with `IMREAD_UNCHANGED` or
  `IMREAD_IGNORE_ORIENTATION` ([flags][cv-flags]). Two formats differ (tested):
  - **TIFF:** `imread` returned no image for a non-square TIFF with orientation
    6, with every flag. `imdecodemulti` returned it upright, even with
    `IMREAD_UNCHANGED`.
  - **AVIF:** `imread` did not turn a rotated AVIF that Pillow wrote.
- Ultralytics' PIL paths, Transformers `load_image`, and Pillow's
  `exif_transpose` turn the image upright ([Ultralytics][ul-predict-pil],
  [Transformers][hf-load]).
- Pillow turns a TIFF upright as it loads it ([source][pil-tiff]).
- Ultralytics reads color and multi-page TIFFs with `imdecodemulti`
  ([source][ul-imread]), so a rotated color TIFF comes back upright (tested).

Boxes and masks must therefore describe the same orientation that the training reader
produces. A Dataset read by two readers with different EXIF handling can give
each reader a different picture for the same labels.

## Infrared trail camera images

Page numbers are the ones printed in the manuals.

- **What the cameras save.** Night images are monochrome: Reconyx HyperFire
  makes "color images by day; monochrome by night" ([manual, p. 3][reconyx]).
  Bushnell Core takes color photos "under sufficient daylight" and black and
  white in the dark ([manual, p. 3][bushnell]), saved "in .jpg format"
  ([p. 6][bushnell]).
- **Stored channels.** Unknown: neither manual states whether night JPEGs hold 1
  channel or 3. Read the files. MegaDetector's gray check accepts both: it
  returns 1.0 for a one-band image, and otherwise the fraction of pixels with
  `R == G == B` ([source][md-gray]).
- **Feeding them to an RGB model.** MegaDetector converts every `L` and `RGBA`
  image to RGB when it opens the file ([source][md-open]). For a 1-channel model,
  Ultralytics `channels: 1` and timm `in_chans=1` sum the pretrained filters
  ([Ultralytics][ul-load], [timm][timm-adapt]).
- **Imprinted data strip.** Bushnell prints date, time, temperature and moon
  phase onto the photo, unless `Time Stamp` is off ([p. 15][bushnell]). Reconyx
  shows data bands, with the moon phase, above and below the image
  ([p. 22][reconyx]).
  MegaDetector crops the top and bottom before its gray check to skip this
  overlay ([source][md-gray]).
- **Resolution.** Settings vary by model: Reconyx offers 1080p or 3.1 MP
  ([p. 16][reconyx]); Bushnell lists 3, 8 and 24 MP (6528 x 3672)
  for the 119936C and 119938C, and 3, 8 and 30 MP (7296 x 4104) for the 119975C
  and 119977C ([p. 23][bushnell]). Neither manual states whether larger sizes
  are interpolated.
- **Camera-trap detector size.** MegaDetector uses the image size in the model's
  metadata. Without one, as in v5a.0.0 and v5b.0.0, it letterboxes to 1280 on the
  long side ([source][md-size]).
- **IR wavelength.** Not stated in either manual: Reconyx names only "Lo-glow"
  and "No-glow" models ([p. 3][reconyx]).

## This repository

Checked at commit `d3ea34a` of `fix-image-input-requirements` (#150), which this
branch contains.

- **Channels.** The built-in loader decodes with TorchVision `read_image` and asks
  for gray or RGB by `model.details.in_channels` ([io_utils][repo-read],
  [trainer][repo-modes]). It gives RGB tensors when that is 3, and one gray channel
  when it is 1. The BGR order of OpenCV and Ultralytics' own readers does not apply
  there. See [Image channels](../agents/data.md#image-channels).
- **Orientation.** The loader turns JPEG, PNG and WebP images upright
  ([io_utils][repo-read]), and image measurements report the upright size
  ([measurements][repo-measure]). It finds WebP by its suffix, so a WebP file named
  `.jpg` is not turned. `run_augment_stage` and the sweep preview read with
  `IMREAD_UNCHANGED`, so they ignore the tag ([augmentations][repo-augment]). See
  [Image orientation](../agents/data.md#image-orientation).
- **Formats.** Preflight allows only file names of the formats that `decode_image`
  documents ([requirements][repo-readable]). It reads names only, so an animated GIF
  passes, and the loader then stops with an error that names the file.
  [Image formats](../agents/data.md#image-formats) describes the converter for BMP,
  TIFF and AVIF.
- **Normalization.** The loader applies `model.details.image_mean` and `image_std`
  to classification crops only ([trainer][repo-normalize]). Inference must be
  configured to match.
- **Size facts.** The model inspectors build no provider model. They read weight
  metadata, docs and config files ([TorchVision][repo-tv], [Transformers][repo-hf]),
  and the strides in Ultralytics' YAML headers ([Ultralytics][repo-ul]).
  `fixed_input_size` is recorded only for the models in the table above whose docs
  support it: preflight cannot catch a wrong size for CLIP, SigLIP, LeViT, PVT or
  MaxViT.
- **16-bit images.** `data.fit` runs Albumentations resize and pad transforms on
  16-bit gray images too, although their docs do not list `uint16`
  ([transforms][repo-fit]).

## Claims without a source

No source states these. Do not cite them as a provider's rule.

| Claim | Basis |
| --- | --- |
| Transformers `load_image` clips 16-bit gray at 255 | Tested; Ultralytics' comment agrees |
| TorchVision converts CMYK, palette and RGBA files in `RGB` and `GRAY` modes | Tested on one file of each |
| OpenCV `imread` returns no image for a rotated, non-square TIFF, and does not turn a rotated AVIF | Tested on files that Pillow wrote |
| Ultralytics returns a rotated color TIFF upright | Tested; three compressions |
| Another size than the trained one fails for DeiT, Hiera and I-JEPA | Read from their docs, which say only that higher resolutions need an option |
| RT-DETR in Transformers needs multiples of 32 | Read from the code, and tested with random weights |
| DETR takes 333 x 517, and DINOv2 takes 230 x 250 | Tested with random weights; shows that they run, not their accuracy |
| A 16-bit image multiplied by `1/255` is not in 0 to 1 | Arithmetic |
| Albumentations resize and pad work on `uint16` | Tested for `data.fit`; their docs list only `uint8` and `float32` |

Unknown, with no evidence either way:

- Whether night JPEGs from these cameras hold 1 channel or 3.
- Whether the cameras interpolate their larger image sizes.
- The IR wavelength of these cameras.
- Whether CLIP, SigLIP, LeViT, PVT and MaxViT accept other sizes: no docs were found.

[tv-decode]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/io/image.py#L294-L338
[tv-mode]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/io/image.py#L29-L56
[tv-presets-cls]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/transforms/_presets.py#L39-L64
[tv-presets-seg]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/transforms/_presets.py#L147-L187
[tv-vit-fixed]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/vision_transformer.py#L271-L272
[tv-vit-patch]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/vision_transformer.py#L180
[tv-vit-weights]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/vision_transformer.py#L351-L593
[tv-swin-pad]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/swin_transformer.py#L153-L155
[tv-resnet-pool]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/resnet.py#L205
[tv-resnet-crop]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/resnet.py#L315
[tv-effnet-pool]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/efficientnet.py#L314
[tv-effnet-crop]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/efficientnet.py#L440-L637
[tv-frcnn-input]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/faster_rcnn.py#L47-L48
[tv-frcnn-size]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/faster_rcnn.py#L172-L173
[tv-frcnn-mean]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/faster_rcnn.py#L277-L280
[tv-retina-size]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/retinanet.py#L422
[tv-size-divisible]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/transform.py#L104
[tv-rcnn-float]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/transform.py#L160-L165
[tv-deeplab]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/segmentation/deeplabv3.py#L145
[cv-flags]: https://github.com/opencv/opencv/blob/4.13.0/modules/imgcodecs/include/opencv2/imgcodecs.hpp#L70-L83
[cv-formats]: https://github.com/opencv/opencv/blob/4.13.0/modules/imgcodecs/include/opencv2/imgcodecs.hpp#L333-L343
[cv-bgr]: https://github.com/opencv/opencv/blob/4.13.0/modules/imgcodecs/include/opencv2/imgcodecs.hpp#L350
[cv-exif]: https://github.com/opencv/opencv/blob/4.13.0/modules/imgcodecs/include/opencv2/imgcodecs.hpp#L365-L366
[pil-modes]: https://github.com/python-pillow/Pillow/blob/13.0.0/docs/handbook/concepts.rst#L33-L61
[pil-luma]: https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/Image.py#L1034-L1036
[pil-exif]: https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/ImageOps.py#L745
[ul-imread]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/utils/patches.py#L22-L63
[ul-formats]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/utils.py#L38-L52
[ul-minsize]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/utils.py#L274
[ul-channels-default]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/utils.py#L786
[ul-cv2flag]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/base.py#L153
[ul-format]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/augment.py#L2521
[ul-train-255]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/models/yolo/detect/train.py#L119
[ul-predict-pre]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/engine/predictor.py#L183-L205
[ul-predict-pil]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/loaders.py#L586-L596
[ul-tensor]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/loaders.py#L673-L692
[ul-load]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/nn/tasks.py#L326-L336
[ul-checkimgsz]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/utils/checks.py#L224-L287
[ul-default]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/cfg/default.yaml#L16
[ul-letterbox]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/augment.py#L1700-L1712
[ul-cls-mean]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/augment.py#L24-L25
[ul-cls-default]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/models/yolo/classify/train.py#L62-L63
[ul-cls-stride]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/nn/tasks.py#L920
[ul-train-stride]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/engine/trainer.py#L357-L358
[ul-cls-tf]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/augment.py#L2917-L2961
[ul-cls-read]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/data/dataset.py#L1296-L1299
[ul-gray]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/en/datasets/detect/coco8-grayscale.md?plain=1#L53
[ul-multispectral]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/en/datasets/detect/coco8-multispectral.md?plain=1#L73
[ul-predict-sources]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/en/modes/predict.md?plain=1#L113-L118
[ul-predict-rect]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/en/modes/predict.md?plain=1#L403-L414
[ul-cls-crop]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/en/tasks/classify.md?plain=1#L86-L87
[hf-load]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/image_utils.py#L475-L514
[hf-channels]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/image_utils.py#L290-L325
[hf-rescale]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/image_processing_utils.py#L192
[hf-constants]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/utils/constants.py#L1-L6
[hf-vit-proc]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/vit/image_processing_vit.py#L20-L27
[hf-detr-proc]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/detr/image_processing_detr.py#L428-L436
[hf-rtdetr-proc]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/rt_detr/image_processing_rt_detr.py#L132-L140
[hf-vit-channels]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/vit/modeling_vit.py#L61-L67
[hf-vit-size]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/vit/modeling_vit.py#L149-L158
[hf-dino-interp]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/dinov2/modeling_dinov2.py#L143-L144
[tv-avif]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/io/image.py#L456-L475
[pil-tiff]: https://github.com/python-pillow/Pillow/blob/13.0.0/src/PIL/TiffImagePlugin.py#L1371-L1373
[hf-rtdetr-fpn]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/rt_detr/modeling_rt_detr.py#L1160-L1161
[hf-dino-pre]: https://huggingface.co/facebook/dinov2-base/blob/f9e44c814b77203eaa57a6bdbbd535f21ede1415/preprocessor_config.json
[hf-dino-cfg]: https://huggingface.co/facebook/dinov2-base/blob/f9e44c814b77203eaa57a6bdbbd535f21ede1415/config.json
[hf-detr-pre]: https://huggingface.co/facebook/detr-resnet-50/blob/1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b/preprocessor_config.json
[hf-rtdetr-pre]: https://huggingface.co/PekingU/rtdetr_r50vd/blob/main/preprocessor_config.json
[timm-vit]: https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/models/vision_transformer.py#L761
[timm-rgb]: https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/data/dataset.py#L32
[timm-adapt]: https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/models/_manipulate.py#L293-L341
[timm-patch]: https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/layers/patch_embed.py#L119-L134
[timm-config]: https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/data/config.py#L10-L49
[dino-patch]: https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/layers/patch_embed.py#L72-L73
[dino-backbone]: https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/hub/backbones.py#L33-L34
[dino-eval]: https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/transforms.py#L77-L91
[alb-types]: https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/augmentations/pixel/transforms.py#L152
[alb-tofloat]: https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/augmentations/other/type_transform.py#L44-L64
[alb-resize]: https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/augmentations/geometric/resize.py#L769-L770
[alb-pad]: https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/augmentations/geometric/pad.py#L433-L434
[alb-normalize]: https://github.com/albumentations-team/albumentations/blob/2.0.8/albumentations/augmentations/pixel/transforms.py#L214
[reconyx]: https://images.reconyx.com/file/HyperFireManual.pdf
[bushnell]: https://cdn.shopify.com/s/files/1/1065/8354/files/119936C_119938C__119975C_119977C_Core_Trail_Camera_rev8.pdf
[md-open]: https://github.com/agentmorris/MegaDetector/blob/80a5dc8b4c231abc7a9609353ab42b49163ad78e/megadetector/visualization/visualization_utils.py#L98-L153
[md-gray]: https://github.com/agentmorris/MegaDetector/blob/80a5dc8b4c231abc7a9609353ab42b49163ad78e/megadetector/visualization/visualization_utils.py#L1444-L1510
[md-size]: https://github.com/agentmorris/MegaDetector/blob/80a5dc8b4c231abc7a9609353ab42b49163ad78e/megadetector/detection/pytorch_detector.py#L780-L789
[tv-vit-interp]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/vision_transformer.py#L789-L797
[tv-ssd-size]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/ssd.py#L131-L132
[tv-ssdlite-size]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/ssdlite.py#L224
[hf-vit-doc]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/vit/modeling_vit.py#L508-L510
[hf-deit-doc]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/deit/modeling_deit.py#L511-L513
[hf-hiera-doc]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/hiera/modeling_hiera.py#L1202-L1204
[hf-ijepa-doc]: https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/ijepa/modeling_ijepa.py#L377-L379
[ul-obb-size]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/macros/yolo-obb-perf.md?plain=1#L3-L7
[ul-obb-yaml]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/ultralytics/cfg/models/v8/yolov8-obb.yaml#L3
[repo-read]: ../../src/sightkit_learn/io_utils.py
[repo-modes]: ../../src/sightkit_learn/training/trainer.py
[repo-normalize]: ../../src/sightkit_learn/training/trainer.py
[repo-measure]: ../../src/sightkit_learn/data/image_measurements.py
[repo-augment]: ../../src/sightkit_learn/data/augmentations.py
[repo-readable]: ../../src/sightkit_learn/config/requirements.py
[repo-fit]: ../../src/sightkit_learn/data/transforms.py
[repo-tv]: ../../src/sightkit_learn/models/sources/TorchHubAdapter.py
[repo-hf]: ../../src/sightkit_learn/models/sources/HFAdapter.py
[repo-ul]: ../../src/sightkit_learn/models/sources/UltralyticsAdapter.py
[tv-resnet-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/resnet.py#L307
[tv-effnet-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/efficientnet.py#L428
[tv-effnet-v2-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/efficientnet.py#L435
[tv-googlenet-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/googlenet.py#L284
[tv-squeeze10-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/squeezenet.py#L130
[tv-squeeze11-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/squeezenet.py#L151
[tv-densenet-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/densenet.py#L260
[tv-convnext-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/convnext.py#L199
[tv-vgg-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/vgg.py#L110
[tv-alexnet-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/alexnet.py#L61
[tv-inception-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/inception.py#L416
[tv-swin-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/swin_transformer.py#L661
[tv-swin2-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/swin_transformer.py#L736
[tv-maxvit-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/maxvit.py#L782
[tv-deeplab-min]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/segmentation/deeplabv3.py#L134
[tv-effnet-v2l-norm]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/efficientnet.py#L725-L726
[tv-vgg-norm]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/vgg.py#L220-L221
[tv-ssd-norm]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/ssd.py#L673-L674
[tv-ssdlite-norm]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/ssdlite.py#L315-L316
[tv-frcnn-320]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/faster_rcnn.py#L761-L762
[tv-keypoint-size]: https://github.com/pytorch/vision/blob/v0.27.1/torchvision/models/detection/keypoint_rcnn.py#L210-L211
[ul-obb-size-11]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/en/models/yolo11.md?plain=1#L112-L116
[ul-obb-size-v8]: https://github.com/ultralytics/ultralytics/blob/v8.4.184/docs/en/models/yolov8.md?plain=1#L126-L130
