"""Detection task batches preserve YOLO labels and delegate native assignment safely."""

from __future__ import annotations

# stdlib
from pathlib import Path
from unittest.mock import create_autospec

# third-party
import pytest
import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss

# project
from sightkit_learn.data.annotations import BBoxAnnotation
from sightkit_learn.training.task_adapters.detection import DetectionTaskAdapter


# ---------------------------------------------------------------------------
# Helpers / local fixtures
# ---------------------------------------------------------------------------


def _annotation(class_ids: list[int], boxes: list[list[float]]) -> BBoxAnnotation:
    """Build an in-memory YOLO annotation for a two-dimensional image sample."""
    return BBoxAnnotation(
        path=Path("sample.txt"),
        class_ids=torch.tensor(class_ids).numpy(),
        boxes=torch.tensor(boxes, dtype=torch.float32).numpy(),
    )


# ---------------------------------------------------------------------------
# DetectionTaskAdapter — batch and loss contracts
# ---------------------------------------------------------------------------


def test_collate_keeps_variable_box_counts_and_normalized_images() -> None:
    """One detection batch retains every class-labelled box without padding targets."""
    adapter = DetectionTaskAdapter(num_classes=10)

    batch = adapter.collate(
        [
            (
                torch.zeros(3, 8, 8, dtype=torch.uint8),
                [_annotation([1], [[0.5, 0.5, 0.4, 0.4]])],
            ),
            (
                torch.full((3, 8, 8), 255, dtype=torch.uint8),
                [_annotation([2, 3], [[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]])],
            ),
        ]
    )

    assert batch.images.shape == (2, 3, 8, 8)
    assert batch.batch_idx.tolist() == [0, 1, 1]
    assert batch.class_ids.tolist() == [1, 2, 3]
    assert batch.boxes.shape == (3, 4)


def test_collate_scales_mixed_bit_depths_to_one_range() -> None:
    """A 16-bit PNG and an 8-bit image that are both white must train as white."""
    box = [_annotation([0], [[0.5, 0.5, 0.4, 0.4]])]
    white = [
        (torch.full((3, 8, 8), 65535, dtype=torch.uint16), box),
        (torch.full((3, 8, 8), 255, dtype=torch.uint8), box),
    ]

    batch = DetectionTaskAdapter(num_classes=1).collate(white)

    torch.testing.assert_close(batch.images, torch.ones(2, 3, 8, 8))


def test_collate_rejects_class_ids_outside_the_selected_taxonomy() -> None:
    """The two-class recipe contract rejects label drift before native assignment."""
    adapter = DetectionTaskAdapter(num_classes=2)

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        adapter.collate(
            [
                (
                    torch.zeros(3, 8, 8, dtype=torch.uint8),
                    [_annotation([2], [[0.5, 0.5, 0.4, 0.4]])],
                )
            ]
        )


def test_loss_sends_normalized_batches_and_returns_named_scalars() -> None:
    """The native model and criterion receive YOLO batch shapes; losses are scalars."""
    adapter = DetectionTaskAdapter(num_classes=2)
    batch = adapter.collate(
        [
            (
                torch.full((3, 32, 32), 255, dtype=torch.uint8),
                [_annotation([0], [[0.5, 0.5, 0.4, 0.4]])],
            ),
            (
                torch.full((3, 32, 32), 255, dtype=torch.uint8),
                [_annotation([0, 1], [[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]])],
            ),
        ]
    )
    anchors = 5
    predictions = {
        "boxes": torch.zeros(2, 64, anchors),
        "scores": torch.zeros(2, 2, anchors),
    }
    foreground = torch.zeros(2, anchors, dtype=torch.bool)
    foreground[:, 0] = True
    assignment = (
        foreground,
        torch.zeros(2, anchors, dtype=torch.long),
        torch.ones(2, anchors, 4),
        torch.zeros(anchors, 2),
        torch.ones(anchors, 1),
    )
    criterion = create_autospec(v8DetectionLoss, instance=True)
    criterion.parse_output.return_value = predictions
    criterion.get_assigned_targets_and_loss.return_value = (
        assignment,
        torch.ones(3),
        {},
    )
    criterion.bbox_decode.return_value = torch.ones(2, anchors, 4)
    model = create_autospec(DetectionModel, instance=True)
    model.parameters.return_value = iter([torch.nn.Parameter(torch.zeros(1))])
    model.return_value = predictions
    model.criterion = criterion

    loss, components = adapter.loss(model, batch)

    (images,) = model.call_args.args
    assert images.shape == (2, 3, 32, 32)
    assert images.dtype == torch.float32
    assert images.max() == 1
    native = criterion.get_assigned_targets_and_loss.call_args.args[1]
    assert {name: value.shape for name, value in native.items()} == {
        "img": (2, 3, 32, 32),
        "batch_idx": (3,),
        "cls": (3, 1),
        "bboxes": (3, 4),
    }
    assert set(components) == {"classification_loss", "giou_loss"}
    for value in (loss, *components.values()):
        assert value.shape == ()
        assert value.dtype == torch.float32
