"""Scan a Dataset folder and load its image / annotation pairs."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from PIL import Image
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms.v2 import functional as F

from sightkit_learn.data.annotations import (
    ANNOTATION_TYPES,
    Annotation,
    group_annotation_files,
)
from sightkit_learn.data.orientation import exif_orientation

_IMAGES_DIR = "images"
_ANNOTATIONS_DIR = "annotations"


def _build_index(
    root: Path, annotation_types: tuple[type[Annotation], ...] | None = None
) -> list[tuple[Path, list[Path]]]:
    """Use this function to scan a dataset root and pair each image with its annotation file(s).

    Scans ``root/images/`` and ``root/annotations/`` by filename stem.
    ``names.yaml`` is excluded from annotation matching.

    Parameters
    ----------
    root : Path
        Root directory containing ``images/`` and ``annotations/``
        subdirectories.
    annotation_types : tuple[type[Annotation], ...], optional
        Types to keep. Files of any other type are left out. The default keeps
        every file.

    Returns
    -------
    list[tuple[Path, list[Path]]]
        Sorted list of ``(image_path, [annotation_paths])`` pairs.

    Raises
    ------
    FileNotFoundError
        If any image has no matching annotation of a kept type.
    """
    images_dir = root / _IMAGES_DIR
    annotations_dir = root / _ANNOTATIONS_DIR

    annotations_by_stem = group_annotation_files(
        path
        for path in sorted(annotations_dir.iterdir())
        if path.is_file()
        and (
            annotation_types is None
            or ANNOTATION_TYPES.get(path.suffix.lower()) in annotation_types
        )
    )

    samples: list[tuple[Path, list[Path]]] = []
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file():
            continue
        ann_paths = annotations_by_stem.get(image_path.stem)
        if ann_paths is None:
            kept = (
                ""
                if annotation_types is None
                else f" of type {' or '.join(kind.__name__ for kind in annotation_types)}"
            )
            raise FileNotFoundError(
                f"no annotation matching image stem {image_path.stem!r}"
                f" in {annotations_dir}{kept}"
            )
        samples.append((image_path, ann_paths))

    return samples


def _turn_upright(image: torch.Tensor, orientation: int) -> torch.Tensor:
    """Turn a ``(C, H, W)`` image upright by its EXIF orientation, from 1 to 8."""
    if orientation in (5, 6, 7, 8):  # stored on its side
        image = image.transpose(-2, -1)
    if orientation in (2, 3, 6, 7):
        image = image.flip(-1)
    if orientation in (3, 4, 7, 8):
        image = image.flip(-2)
    return image


def _read_image_tensor(
    path: Path, mode: ImageReadMode = ImageReadMode.UNCHANGED
) -> torch.Tensor:
    """Use this function to load an image as a ``(C, H, W)`` tensor using TorchVision's decoding.

    The image is turned upright by its EXIF orientation, as image viewers and
    labeling tools show it.

    Parameters
    ----------
    path : Path
        Path to the image file.
    mode : ImageReadMode, optional
        Channels to decode to. The default keeps the channels in the file.

    Returns
    -------
    torch.Tensor
        Image tensor of shape ``(C, H, W)`` with the channel count of
        ``mode``, retaining the supported source bit depth, such as uint8 or uint16 PNG.

    Raises
    ------
    ValueError
        If the file is an animation, which has more than one image.
    """
    image = read_image(str(path), mode=mode, apply_exif_orientation=True)
    if image.ndim != 3:  # TorchVision decodes an animated GIF to (N, C, H, W)
        raise ValueError(f"{path} is an animation with {len(image)} images, not one")
    if path.suffix.lower() == ".webp":
        # TorchVision applies the orientation only to JPEG and PNG files.
        with Image.open(path) as header:
            image = _turn_upright(image, exif_orientation(header))
    if mode is ImageReadMode.GRAY and image.shape[0] != 1:
        # TorchVision ignores GRAY for WebP and GIF files.
        image = F.rgb_to_grayscale(image[:3])
    return image


def _load_annotation(path: Path) -> Annotation:
    """Use this function to load an annotation file, dispatching to the correct type by extension.

    Parameters
    ----------
    path : Path
        Path to the annotation file. Extension determines the annotation type:
        ``.png``/``.jpg``/``.bmp`` → :class:`~sightkit_learn.data.annotations.MaskAnnotation`;
        ``.txt`` → :class:`~sightkit_learn.data.annotations.BBoxAnnotation`.

    Returns
    -------
    Annotation
        A fully loaded annotation object.

    Raises
    ------
    NotImplementedError
        If the file extension has no registered annotation loader.
    """
    suffix = path.suffix.lower()
    annotation_type = ANNOTATION_TYPES.get(suffix)
    if annotation_type is None:
        raise NotImplementedError(f"no annotation loader for {suffix!r}: {path}")
    return annotation_type(path=path).load()


class DatasetSource:
    """Scans a root directory and loads image / annotation pairs on demand.

    Owns all filesystem scanning and disk I/O. Inject into
    :class:`~sightkit_learn.data.dataset.AnnotationDataset` or
    :class:`~sightkit_learn.data.dataset.StreamingAnnotationDataset`.

    Parameters
    ----------
    root : str or Path
        Root directory containing ``images/`` and ``annotations/``
        subdirectories.
    mode : ImageReadMode, optional
        Channels to decode every image to, such as ``GRAY`` or ``RGB``. The
        default keeps the channels in each file.
    annotation_types : tuple[type[Annotation], ...], optional
        Annotation types to load. Files of any other type are never opened. The
        default loads every file.
    """

    def __init__(
        self,
        root: str | Path,
        mode: ImageReadMode = ImageReadMode.UNCHANGED,
        annotation_types: tuple[type[Annotation], ...] | None = None,
    ) -> None:
        self._index = _build_index(Path(root), annotation_types)
        self._mode = mode

    def __len__(self) -> int:
        """Return the total number of image / annotation pairs."""
        return len(self._index)

    def load(self, index: int) -> tuple[torch.Tensor, list[Annotation]]:
        """Load and return one image / annotation pair.

        Parameters
        ----------
        index : int
            Sample index.

        Returns
        -------
        tuple[torch.Tensor, list[Annotation]]
            ``(image, annotations)`` where the image is a ``(C, H, W)`` tensor
            with the decoder's channel count and dtype.
        """
        img_path, _ = self._index[index]
        return _read_image_tensor(img_path, self._mode), self.load_annotations(index)

    def load_annotations(self, index: int) -> list[Annotation]:
        """Load the annotations of one sample without reading its image.

        Parameters
        ----------
        index : int
            Sample index.

        Returns
        -------
        list[Annotation]
            Loaded annotations, one per annotation file.
        """
        _, ann_paths = self._index[index]
        return [_load_annotation(p) for p in ann_paths]

    def partition(self, worker_id: int, num_workers: int) -> DatasetSource:
        """Return a view covering only this worker's contiguous slice of the index.

        Parameters
        ----------
        worker_id : int
            Zero-based worker index.
        num_workers : int
            Total number of workers.

        Returns
        -------
        DatasetSource
            A shallow copy whose ``_index`` covers only this worker's slice.
        """
        per_worker = math.ceil(len(self._index) / num_workers)
        start = worker_id * per_worker
        sliced: DatasetSource = object.__new__(DatasetSource)
        sliced._index = self._index[start : start + per_worker]
        sliced._mode = self._mode
        return sliced
