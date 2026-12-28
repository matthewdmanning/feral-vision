"""Image preprocessing and the joint image/annotation size fit used in training."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import cv2
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from sightkit_learn.config.schema import ImageFit
from sightkit_learn.data.annotations import (
    Annotation,
    BBoxAnnotation,
    MaskAnnotation,
)

# Border gray used by Ultralytics, as a share of the 8-bit range.
_PAD_GRAY = 114 / 255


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
    return F.to_dtype(F.to_image(resized), dtype=torch.float32, scale=True)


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
        Non-empty ``(N, 4)`` array or tensor of pixel XYXY boxes. Parts outside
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


class FitImage(v2.Transform):
    """Give an image, its boxes, and its masks one square size.

    Parameters
    ----------
    size : int
        Side of the output square in pixels.
    fit : str, default="resize"
        An :class:`~sightkit_learn.config.schema.ImageFit` value. ``resize``
        stretches the whole image. ``pad`` keeps the image shape and centers it
        on a gray square. ``crop_to_box`` cuts one window around all boxes and
        resizes it; without boxes it resizes the whole image.
    margin : float, default=0.1
        ``crop_to_box`` border on each side, as a fraction of the box size.
    """

    def __init__(self, size: int, fit: str = "resize", margin: float = 0.1) -> None:
        super().__init__()
        self.size = size
        self.fit = ImageFit(fit)
        self.margin = margin

    def check_inputs(self, flat_inputs: list[Any]) -> None:
        """Reject masks for ``pad``, where a filled pixel would count as a class.

        Parameters
        ----------
        flat_inputs : list[Any]
            Every value in the sample.

        Raises
        ------
        ValueError
            If the sample has a mask and the fit is ``pad``.
        """
        if self.fit is ImageFit.pad and v2.has_any(flat_inputs, tv_tensors.Mask):
            raise ValueError(
                "fit 'pad' does not support masks: a filled mask pixel would"
                " count as a class. Use 'resize' or 'crop_to_box'."
            )

    def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
        """Choose the scaled size and border, or the window to cut out.

        Parameters
        ----------
        flat_inputs : list[Any]
            The images, boxes, and masks in the sample.

        Returns
        -------
        dict[str, Any]
            ``size`` and ``padding`` for ``pad``; ``window`` otherwise.
        """
        height, width = v2.query_size(flat_inputs)
        if self.fit is ImageFit.pad:
            scale = self.size / max(height, width)
            new_height = max(1, round(height * scale))
            new_width = max(1, round(width * scale))
            top = (self.size - new_height) // 2
            left = (self.size - new_width) // 2
            right = self.size - new_width - left
            bottom = self.size - new_height - top
            return {
                "size": [new_height, new_width],
                "padding": [left, top, right, bottom],
            }

        window = (0, 0, height, width)
        if self.fit is ImageFit.crop_to_box and v2.has_any(
            flat_inputs, tv_tensors.BoundingBoxes
        ):
            boxes = v2.get_bounding_boxes(flat_inputs)
            if len(boxes):
                corners = F.convert_bounding_box_format(
                    boxes, new_format=tv_tensors.BoundingBoxFormat.XYXY
                )
                window = crop_window(corners, (height, width), self.margin)
        return {"window": window}

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        """Apply the chosen geometry to one image, box set, or mask.

        Parameters
        ----------
        inpt : Any
            Image, boxes, or mask.
        params : dict[str, Any]
            Result of :meth:`make_params`.

        Returns
        -------
        Any
            The same type at the new size.
        """
        if self.fit is ImageFit.pad:
            resized = F.resize(inpt, params["size"])
            return F.pad(resized, params["padding"], fill=_pad_fill(inpt))
        return F.resized_crop(inpt, *params["window"], [self.size, self.size])


def _pad_fill(image: Any) -> float:
    """Return the border gray for the value range of an image.

    Parameters
    ----------
    image : Any
        Image tensor or PIL image. Floating-point images use the range 0 to 1.

    Returns
    -------
    float
        Fill value: 114 for 8-bit images.
    """
    if not isinstance(image, torch.Tensor):
        return 114
    if image.is_floating_point():
        return _PAD_GRAY
    return round(_PAD_GRAY * torch.iinfo(image.dtype).max)


def yolo_to_pixel_boxes(
    boxes: np.ndarray, image_size: tuple[int, int]
) -> tv_tensors.BoundingBoxes:
    """Convert normalized YOLO boxes to TorchVision pixel boxes.

    Parameters
    ----------
    boxes : numpy.ndarray
        ``(N, 4)`` normalized ``x_center y_center width height`` boxes.
    image_size : tuple[int, int]
        Image ``(height, width)``.

    Returns
    -------
    torchvision.tv_tensors.BoundingBoxes
        The same boxes in pixels, in CXCYWH format.
    """
    height, width = image_size
    scale = torch.tensor([width, height, width, height], dtype=torch.float32)
    return tv_tensors.BoundingBoxes(
        torch.as_tensor(boxes, dtype=torch.float32) * scale,
        format="CXCYWH",
        canvas_size=(height, width),
    )


class AnnotationTransform:
    """Run a TorchVision v2 transform on an image and its project annotations.

    Boxes return to normalized YOLO values for the new image size. Annotation
    types other than boxes and masks pass through unchanged.

    Parameters
    ----------
    transform : callable
        Joint v2 transform, such as :class:`FitImage`. It must keep every box,
        because class ids are not passed to it.
    """

    def __init__(self, transform: Callable[..., Any]) -> None:
        self.transform = transform

    def __call__(
        self, image: torch.Tensor, annotations: list[Annotation]
    ) -> tuple[torch.Tensor, list[Annotation]]:
        """Transform one sample.

        Parameters
        ----------
        image : torch.Tensor
            ``(C, H, W)`` image.
        annotations : list[Annotation]
            Loaded annotations of the image. They are not modified.

        Returns
        -------
        tuple[torch.Tensor, list[Annotation]]
            The transformed image and new annotations.
        """
        height, width = image.shape[-2:]
        targets: list[Any] = []
        for annotation in annotations:
            if isinstance(annotation, BBoxAnnotation):
                assert annotation.boxes is not None
                targets.append(yolo_to_pixel_boxes(annotation.boxes, (height, width)))
            elif isinstance(annotation, MaskAnnotation):
                targets.append(tv_tensors.Mask(annotation.mask))
            else:
                targets.append(None)

        fitted, moved = self.transform(tv_tensors.Image(image), targets)

        results: list[Annotation] = []
        for annotation, target in zip(annotations, moved, strict=True):
            if isinstance(annotation, BBoxAnnotation):
                new_height, new_width = target.canvas_size
                scale = torch.tensor([new_width, new_height, new_width, new_height])
                boxes = target.as_subclass(torch.Tensor) / scale
                annotation = replace(annotation, boxes=boxes.numpy())
            elif isinstance(annotation, MaskAnnotation):
                mask = target.as_subclass(torch.Tensor).numpy()
                annotation = replace(annotation, mask=mask)
            results.append(annotation)
        return fitted.as_subclass(torch.Tensor), results
