"""Structured-config dataclasses.

These are registered in :mod:`sightkit_learn.config.store` so that each YAML in
``conf/`` merges *onto* a typed node (Hydra's schema-as-defaults pattern). The
composed object stays a struct-mode ``DictConfig`` — fully mergeable and
CLI-overridable — while gaining type checking and rejecting unknown keys.

Required-at-runtime fields use ``omegaconf.MISSING``; everything else defaults to
a constant from :mod:`sightkit_learn.constants` (no magic numbers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from omegaconf import MISSING

from sightkit_learn.constants import DOWNLOAD_TIMEOUT_SECONDS


# --- Data -------------------------------------------------------------------
class ImageFit(str, Enum):
    """How the built-in training loader makes every image one square size.

    Member names equal their values because OmegaConf reads enums by name.
    """

    resize = "resize"  # stretch the whole image to the square
    pad = "pad"  # keep the shape and fill the rest of the square with gray
    crop_to_box = "crop_to_box"  # cut out the boxes, then resize the cut


@dataclass
class DataConfig:
    """Dataset location, image size, and validation split."""

    source: str = "local"
    root: str = "data"
    image_size: int = 256
    fit: ImageFit = ImageFit.resize
    # crop_to_box only: border on each side, as a fraction of the box size.
    crop_margin: float = 0.1
    val_split: float = 0.2
    # Per-class morphological similarity to the target species (cat=1.0 anchor).
    # Length must match num_classes in the dataset. Empty list = uniform weights.
    class_similarity: list[float] = field(default_factory=list)


# --- Model --------------------------------------------------------------
class LocationType(str, Enum):
    """What kind of value ``SourceConfig.location`` holds.

    Member names equal their values because OmegaConf reads enums by name.
    """

    import_path = "import_path"  # dotted Python import path, e.g. ultralytics.YOLO
    url = "url"  # web page, e.g. a Hugging Face model page
    hub_entrypoint = "hub_entrypoint"  # Torch Hub hubconf.py function name


@dataclass
class SourceConfig:
    """Where a model architecture or weights come from. Resolved by source adapter."""

    source: str = MISSING  # discriminator: hf_hub | torch_hub | ultralytics | ...
    id: str = MISSING  # hub repo ID, model name, dotted class path, or URL
    location: str = MISSING  # stable source location or dotted local class path
    location_type: LocationType = LocationType.import_path  # how to read location
    # Training output sizes by name: classes, keypoints, or a source's own
    # sizes. Empty keeps the source's pretrained head.
    output_size: dict[str, int] = field(default_factory=dict)
    num_classes: Optional[int] = None  # legacy; read as output_size.classes
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class WeightsConfig:
    """Weight files to fetch and load. Independent of architecture source."""

    source: str = MISSING
    id: list[str] = field(default_factory=list)  # filenames, hub asset names, etc.
    location: Optional[str] = None  # local path; None = hub loads directly into memory


@dataclass
class ArchitectureDetails:
    """Architecture facts recorded by the model inspector or by hand.

    ``in_channels`` is required for training: see
    :func:`~sightkit_learn.config.requirements.required_image_channels`. The other
    facts are optional, and are set only from what the provider documents.
    :func:`~sightkit_learn.models.architecture.check_image_size` compares an image
    size with the size facts.

    ``output_size`` holds the pretrained model's output sizes by name, such as
    ``classes`` and ``keypoints``, or ``out_features`` (the last layer's size)
    when no known head matched; the training sizes are
    ``SourceConfig.output_size``. ``read_from`` names where the facts came from
    (meta build, weights metadata, provider config, ...).
    """

    in_channels: Optional[int] = None
    output_size: dict[str, int] = field(default_factory=dict)
    input_size: Optional[list[int]] = None  # [height, width] the weights expect
    min_input_size: Optional[list[int]] = None  # [height, width]
    size_divisor: Optional[int] = None  # each image side must be a multiple of it
    fixed_input_size: Optional[bool] = None  # True: only input_size is accepted
    num_params: Optional[int] = None
    read_from: list[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    """Single source of truth for a model. architecture is required; weights is optional."""

    architecture: SourceConfig = MISSING
    weights: Optional[WeightsConfig] = None
    details: Optional[ArchitectureDetails] = None


# --- Training sub-configs ---------------------------------------------------
@dataclass
class OptimConfig:
    """Base contract for optimizer configs. Subclass for each concrete variant."""

    _target_: str = MISSING
    _partial_: bool = True


@dataclass
class LossFnConfig:
    """Base contract for loss function configs. Subclass for each concrete variant."""

    _target_: str = MISSING


@dataclass
class SchedulerConfig:
    """Base contract for scheduler configs. Subclass for each concrete variant."""

    _target_: str = MISSING
    _partial_: bool = True


# --- Optim variants ---------------------------------------------------------
@dataclass
class AdamWConfig(OptimConfig):
    """Settings for ``torch.optim.AdamW``."""

    _target_: str = "torch.optim.AdamW"
    lr: float = 1e-3
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    weight_decay: float = 1e-2
    amsgrad: bool = False


@dataclass
class AdamConfig(OptimConfig):
    """Settings for ``torch.optim.Adam``."""

    _target_: str = "torch.optim.Adam"
    lr: float = 1e-3
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    weight_decay: float = 0.0
    amsgrad: bool = False


@dataclass
class SGDConfig(OptimConfig):
    """Settings for ``torch.optim.SGD``."""

    _target_: str = "torch.optim.SGD"
    lr: float = 1e-2
    momentum: float = 0.9
    dampening: float = 0.0
    weight_decay: float = 0.0
    nesterov: bool = False


@dataclass
class RMSpropConfig(OptimConfig):
    """Settings for ``torch.optim.RMSprop``."""

    _target_: str = "torch.optim.RMSprop"
    lr: float = 1e-2
    alpha: float = 0.99
    eps: float = 1e-8
    weight_decay: float = 0.0
    momentum: float = 0.0
    centered: bool = False


@dataclass
class RAdamConfig(OptimConfig):
    """Settings for ``torch.optim.RAdam``."""

    _target_: str = "torch.optim.RAdam"
    lr: float = 1e-3
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])
    eps: float = 1e-8
    weight_decay: float = 0.0


# --- Scheduler variants -----------------------------------------------------
@dataclass
class CosineAnnealingConfig(SchedulerConfig):
    """Settings for ``CosineAnnealingLR``."""

    _target_: str = "torch.optim.lr_scheduler.CosineAnnealingLR"
    T_max: int = 50
    eta_min: float = 0.0
    last_epoch: int = -1


@dataclass
class LinearLRConfig(SchedulerConfig):
    """Settings for ``LinearLR``."""

    _target_: str = "torch.optim.lr_scheduler.LinearLR"
    start_factor: float = 0.3333333333333333
    end_factor: float = 1.0
    total_iters: int = 5
    last_epoch: int = -1


@dataclass
class StepLRConfig(SchedulerConfig):
    """Settings for ``StepLR``."""

    _target_: str = "torch.optim.lr_scheduler.StepLR"
    step_size: int = 10
    gamma: float = 0.1
    last_epoch: int = -1


@dataclass
class ReduceLROnPlateauConfig(SchedulerConfig):
    """Settings for ``ReduceLROnPlateau``."""

    _target_: str = "torch.optim.lr_scheduler.ReduceLROnPlateau"
    mode: str = "min"
    factor: float = 0.1
    patience: int = 10
    threshold: float = 1e-4
    threshold_mode: str = "rel"
    cooldown: int = 0
    min_lr: float = 0.0
    eps: float = 1e-8


@dataclass
class CosineWarmRestartsConfig(SchedulerConfig):
    """Settings for ``CosineAnnealingWarmRestarts``."""

    _target_: str = "torch.optim.lr_scheduler.CosineAnnealingWarmRestarts"
    T_0: int = 10
    T_mult: int = 1
    eta_min: float = 0.0
    last_epoch: int = -1


# --- Loss variants ----------------------------------------------------------
@dataclass
class CrossEntropyConfig(LossFnConfig):
    """Settings for ``torch.nn.CrossEntropyLoss``."""

    _target_: str = "torch.nn.CrossEntropyLoss"
    reduction: str = "mean"
    label_smoothing: float = 0.0
    ignore_index: int = -100


@dataclass
class BCEWithLogitsConfig(LossFnConfig):
    """Settings for ``torch.nn.BCEWithLogitsLoss``."""

    _target_: str = "torch.nn.BCEWithLogitsLoss"
    reduction: str = "mean"


@dataclass
class MSELossConfig(LossFnConfig):
    """Settings for ``torch.nn.MSELoss``."""

    _target_: str = "torch.nn.MSELoss"
    reduction: str = "mean"


@dataclass
class L1LossConfig(LossFnConfig):
    """Settings for ``torch.nn.L1Loss``."""

    _target_: str = "torch.nn.L1Loss"
    reduction: str = "mean"


@dataclass
class NLLLossConfig(LossFnConfig):
    """Settings for ``torch.nn.NLLLoss``."""

    _target_: str = "torch.nn.NLLLoss"
    reduction: str = "mean"
    ignore_index: int = -100


# --- Training ---------------------------------------------------------------
@dataclass
class TrainConfig:
    """Training loop, task, checkpoint, and collaborator settings."""

    epochs: int = 50
    batch_size: int = 32
    num_workers: int = 0
    device: str = "cuda"
    task: str = "generic"
    loss_mode: str = "auto"
    aux_weight: float = 0.5
    best_model_path: str = "models/registry/best.pt"
    dataloader: Any = None
    collate_fn: Any = None
    monitor: Optional[str] = None
    mode: str = "min"
    scheduler_monitor: Optional[str] = None
    num_classes: int = 0
    optim: OptimConfig = MISSING
    loss_fn: Optional[LossFnConfig] = None
    scheduler: Optional[SchedulerConfig] = None
    seed: int = 0  # the only seed of a training run


# --- Inference --------------------------------------------------------------
@dataclass
class InferenceConfig:
    """Native MLflow inference and optional task-specific processing settings."""

    model_uri: Optional[str] = None
    call_mode: str = "auto"
    load_kwargs: dict[str, Any] = field(default_factory=dict)
    forward_kwargs: dict[str, Any] = field(default_factory=dict)
    preprocess: Any = None
    postprocess: Any = None
    dataloader: Any = None
    collate_fn: Any = None
    input_selector: Any = None
    target_selector: Any = None
    threshold: float = 0.5
    device: str = "cpu"
    tta: bool = False
    min_box_area: int = 1


# --- Experiment tracking ----------------------------------------------------
@dataclass
class TrackingConfig:
    """MLflow run and model publication settings."""

    tracking_uri: str = MISSING
    experiment_name: str = MISSING
    model_name: str = "pytorch_model"
    serialization_format: str = "pickle"
    input_example: Any = None
    signature: Any = None
    pip_requirements: list[str] | None = None  # None lets MLflow infer them


# --- Augmentation -----------------------------------------------------------
@dataclass
class AugmentationConfig:
    """A named, seeded sequence of Albumentations operations."""

    name: str = MISSING
    seed: int = 0
    # Ordered Albumentations operation mappings. Each mapping declares its
    # class name and operation-specific parameters, including probability.
    ops: list[dict[str, Any]] = field(default_factory=list)


# --- Acquisition ------------------------------------------------------------
@dataclass
class SourceFileConfig:
    """One published source file and the checksum that pins its contents."""

    uri: str = MISSING  # gs://, https://, http://, file:// or a local path
    md5: str = MISSING  # lowercase hex digest, checked before unpacking


@dataclass
class AcquisitionConfig:
    """Data-workflow inputs that turn published source files into a Dataset.

    Acquisition is composed by its own entrypoint, never by a Run Recipe.
    ``workspace`` receives ``payload/`` (the Dataset) and the sibling
    ``dataset-input.json`` provenance record; an already complete workspace
    makes acquisition a no-op. ``converter`` is a partial Hydra target called
    as ``converter(unpacked_sources, payload)``.
    """

    name: str = MISSING
    license: str = MISSING
    sources: dict[str, SourceFileConfig] = field(default_factory=dict)
    converter: Any = MISSING
    workspace: str = MISSING
    dry_run: bool = False
    timeout_seconds: float = DOWNLOAD_TIMEOUT_SECONDS


# --- Image conversion -------------------------------------------------------
class ImageFormat(str, Enum):
    """File format of converted images."""

    png = "png"  # keeps every 8-bit pixel value
    jpeg = "jpeg"  # smaller files, but loses detail


class ImageLoss(str, Enum):
    """Data that an image can lose when it is converted."""

    pages = "pages"  # every page except the main one
    transparency = "transparency"  # the alpha channel, in JPEG only
    cmyk = "cmyk"  # print colors, converted to RGB
    bit_depth = "bit_depth"  # all but the top 8 bits of each channel


@dataclass
class ConversionConfig:
    """Data-workflow step that makes images readable for the built-in loader.

    Its own entrypoint composes it, never a Run Recipe. ``source`` and
    ``destination`` are workspaces: folders that hold ``payload/`` and
    ``dataset-input.json``. An image that would lose data stops the step, unless
    ``accept_loss`` lists that loss.
    """

    source: str = MISSING
    destination: str = MISSING
    format: ImageFormat = ImageFormat.png
    quality: int = 95  # JPEG only
    accept_loss: list[ImageLoss] = field(default_factory=list)


# --- Top-level (type-hint convenience; group schemas are what get registered) ---
@dataclass
class Config:
    """Every group that a complete Run Recipe composes."""

    data: DataConfig = MISSING
    model: ModelConfig = MISSING
    train: TrainConfig = MISSING
    inference: InferenceConfig = MISSING
    tracking: TrackingConfig = MISSING
    augmentation: AugmentationConfig = MISSING
