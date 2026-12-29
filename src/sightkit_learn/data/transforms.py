"""Image preprocessing and the joint image/annotation size fit used in training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.augmentations.crops.transforms import BaseCrop

from sightkit_learn.config.schema import ImageFit
from sightkit_learn.data.annotations import (
    Annotation,
    BBoxAnnotation,
    MaskAnnotation,
)

# Border gray used by Ultralytics, for the value range of each image type.
_PAD_GRAY = {
    np.dtype(np.uint8): 114,
    np.dtype(np.uint16): 114 * 257,
    np.dtype(np.float32): 114 / 255,
}
# Mask value of border pixels, which show no part of the image. TorchVision's
# segmentation references ignore the same value.
MASK_FILL = 255


def preprocess(image: np.ndarray, size: int = 256) -> torch.Tensor:
    """Convert a cv2-loaded image into a model-ready tensor.

    Steps: convert BGR(A)/grayscale to 3-channel RGB, resize to
    ``(size, size)``, scale to ``[0, 1]`` float32, and return as a CHW tensor.

    Parameters
    ----------
    image:
        An image as loaded by ``cv2.imread`` — ``(H, W)`` grayscale,
        ``(H, W, 3)`` BGR, or ``(H, W, 4)`` BGRA, dtype ``uint8``.
    size:
        Target square side length.

    Returns
    -------
    torch.Tensor
        A ``(3, size, size)`` float32 tensor with values in ``[0, 1]``.
    """
    if image.ndim == 2:
        # Grayscale -> RGB.
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        # BGRA (alpha) -> RGB (drop alpha).
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"unsupported image shape for preprocessing: {image.shape}")

    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return _to_chw_tensor(resized).float() / 255


def crop_window(
    boxes: Any, image_size: tuple[int, int], margin: float
) -> tuple[int, int, int, int]:
    """Find one crop window that holds every box.

    The window is the joined boxes plus the margin, grown to a square. It moves
    to stay inside the image. A side longer than the image is cut to the image,
    so the window is not square when the boxes are wider than the image is tall.

    Parameters
    ----------
    boxes : array-like
        Non-empty ``(N, 4)`` array of pixel XYXY boxes. Parts outside
        the image are ignored.
    image_size : tuple[int, int]
        Image ``(height, width)``.
    margin : float
        Border on each side, as a fraction of the joined box size.

    Returns
    -------
    tuple[int, int, int, int]
        Window as ``(top, left, height, width)``.
    """
    height, width = image_size
    limits = np.array([width, height])
    corners = np.asarray(boxes, dtype=np.float64)
    low = np.clip(corners[:, :2].min(axis=0), 0, limits)
    high = np.clip(corners[:, 2:].max(axis=0), 0, limits)
    border = margin * (high - low)
    low = np.floor(low - border).astype(int)
    high = np.ceil(high + border).astype(int)

    side = max(1, *(high - low))
    window = np.minimum(side, limits)
    start = np.clip(low - (window - (high - low)) // 2, 0, limits - window)
    left, top = start.tolist()
    crop_width, crop_height = window.tolist()
    return top, left, crop_height, crop_width


def _to_chw_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert an ``(H, W, C)`` array to a ``(C, H, W)`` tensor of the same type."""
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


class CropToBoxes(BaseCrop):
    """Cut one window around all boxes; keep the whole image without boxes.

    Parameters
    ----------
    margin : float, default=0.1
        Border on each side, as a fraction of the joined box size.
    """

    def __init__(self, margin: float = 0.1) -> None:
        super().__init__(p=1.0)
        self.margin = margin

    def get_params_dependent_on_data(
        self, params: dict[str, Any], data: dict[str, Any]
    ) -> dict[str, Any]:
        """Choose the window from the boxes of the sample.

        Parameters
        ----------
        params : dict[str, Any]
            Holds the image ``shape``.
        data : dict[str, Any]
            Holds ``bboxes`` as normalized XYXY rows.

        Returns
        -------
        dict[str, Any]
            ``crop_coords`` as pixel ``(x_min, y_min, x_max, y_max)``.
        """
        height, width = params["shape"][:2]
        boxes = data["bboxes"]
        if not len(boxes):
            return {"crop_coords": (0, 0, width, height)}
        # Rounding stops float noise from adding a pixel to the window.
        corners = np.round(boxes[:, :4] * [width, height, width, height], 2)
        top, left, crop_height, crop_width = crop_window(
            corners, (height, width), self.margin
        )
        return {"crop_coords": (left, top, left + crop_width, top + crop_height)}


class AnnotationTransform:
    """Run Albumentations transforms on an image and its project annotations.

    The image, boxes, and masks change together. A box without a size or past the
    image edge raises ``ValueError``. Other annotation types pass through
    unchanged.

    Parameters
    ----------
    transforms : Sequence[albumentations.BasicTransform]
        Transforms to run in order.
    """

    def __init__(self, transforms: Sequence[A.BasicTransform]) -> None:
        self.pipeline = A.Compose(
            list(transforms),
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_ids", "owners"],
                clip=True,  # only rounding is left to clip after check_boxes
            ),
        )

    def __call__(self, image: Any, annotations: list[Annotation] | None = None) -> Any:
        """Transform one sample.

        Parameters
        ----------
        image : torch.Tensor or array-like
            ``(C, H, W)`` tensor, or an ``(H, W)`` or ``(H, W, C)`` array or PIL
            image.
        annotations : list[Annotation], optional
            Loaded annotations of the image. They are not modified.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, list[Annotation]]
            The ``(C, H, W)`` image, with new annotations when any were given.
        """
        if isinstance(image, torch.Tensor):
            pixels = np.ascontiguousarray(image.permute(1, 2, 0).numpy())
        else:
            pixels = np.atleast_3d(np.asarray(image))

        boxes = [np.zeros((0, 4), dtype=np.float32)]
        class_ids = [np.zeros(0, dtype=np.int64)]
        owners = [np.zeros(0, dtype=np.int64)]
        masks: dict[int, np.ndarray] = {}
        for index, annotation in enumerate(annotations or []):
            if isinstance(annotation, BBoxAnnotation):
                assert annotation.boxes is not None
                assert annotation.class_ids is not None
                annotation.check_boxes()
                boxes.append(annotation.boxes)
                class_ids.append(annotation.class_ids)
                owners.append(np.full(len(annotation.boxes), index))
            elif isinstance(annotation, MaskAnnotation):
                assert annotation.mask is not None
                masks[index] = annotation.mask

        output = self.pipeline(
            image=pixels,
            bboxes=np.concatenate(boxes),
            class_ids=np.concatenate(class_ids),
            owners=np.concatenate(owners),
            **({"masks": list(masks.values())} if masks else {}),
        )
        fitted = _to_chw_tensor(output["image"])
        if annotations is None:
            return fitted

        moved_boxes = np.asarray(output["bboxes"], dtype=np.float32).reshape(-1, 4)
        moved_ids = np.asarray(output["class_ids"], dtype=np.int64)
        moved_owners = np.asarray(output["owners"], dtype=np.int64)
        moved_masks = dict(zip(masks, output.get("masks", []), strict=True))
        results: list[Annotation] = []
        for index, annotation in enumerate(annotations):
            if isinstance(annotation, BBoxAnnotation):
                own = moved_owners == index
                annotation = replace(
                    annotation, boxes=moved_boxes[own], class_ids=moved_ids[own]
                )
            elif isinstance(annotation, MaskAnnotation):
                annotation = replace(annotation, mask=moved_masks[index])
            results.append(annotation)
        return fitted, results


class FitImage:
    """Give an image, its boxes, and its masks one square size.

    Parameters
    ----------
    size : int
        Side of the output square in pixels.
    fit : str, default="resize"
        An :class:`~sightkit_learn.config.schema.ImageFit` value. ``resize``
        stretches the whole image. ``pad`` keeps the image shape and centers it
        on a gray square, as Ultralytics does; border pixels of a mask get
        :data:`MASK_FILL`. ``crop_to_box`` cuts one window around all boxes and
        resizes it; without boxes it resizes the whole image.
    margin : float, default=0.1
        ``crop_to_box`` border on each side, as a fraction of the box size.
    scale : bool, default=False
        Return float pixels from 0 to 1 instead of the type of the image.
    normalization : tuple of (mean, std), optional
        One mean and one standard deviation for each channel, for pixels from 0 to
        1. The image is scaled, and then normalized with them.
    """

    def __init__(
        self,
        size: int,
        fit: str = "resize",
        margin: float = 0.1,
        scale: bool = False,
        normalization: tuple[Sequence[float], Sequence[float]] | None = None,
    ) -> None:
        self.fit = ImageFit(fit)
        finish: list[A.BasicTransform] = []
        if scale or normalization is not None:
            finish.append(A.ToFloat(p=1.0))
        if normalization is not None:
            mean, std = map(tuple, normalization)
            finish.append(A.Normalize(mean, std, max_pixel_value=1.0, p=1.0))
        # Averaging pixels avoids jagged edges when a large image shrinks.
        resize = A.Resize(size, size, area_for_downscale="image", p=1.0)
        self._transforms: dict[Any, AnnotationTransform] = {}
        for dtype, gray in _PAD_GRAY.items():
            if self.fit is ImageFit.pad:
                steps = [
                    A.LongestMaxSize(size, p=1.0),
                    A.PadIfNeeded(
                        size,
                        size,
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=gray,
                        fill_mask=MASK_FILL,
                        p=1.0,
                    ),
                ]
            elif self.fit is ImageFit.crop_to_box:
                steps = [CropToBoxes(margin), resize]
            else:
                steps = [resize]
            self._transforms[dtype] = AnnotationTransform([*steps, *finish])

    def __call__(self, image: Any, annotations: list[Annotation] | None = None) -> Any:
        """Fit one sample; see :meth:`AnnotationTransform.__call__`.

        Parameters
        ----------
        image : torch.Tensor or array-like
            8-bit, 16-bit, or 0 to 1 float32 image.
        annotations : list[Annotation], optional
            Loaded annotations of the image.

        Returns
        -------
        torch.Tensor or tuple[torch.Tensor, list[Annotation]]
            The square image, with new annotations when any were given.
        """
        # An empty slice shows the type without copying the pixels.
        dtype = np.asarray(
            image[:0] if isinstance(image, torch.Tensor) else image
        ).dtype
        return self._transforms[dtype](image, annotations)
