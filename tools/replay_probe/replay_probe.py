"""Replay augmentation recipes and record per-item digests for cross-machine comparison.

Every applicable Albumentations 2.0.8 image or dual transform runs alone with
``p=1``. Composite recipes stack noise, weather, distortion and geometric ops.
Each item is seeded from ``sha256(recipe_seed, recipe_name, item_id)``.

Usage::

    python replay_probe.py IMAGE_DIR [IMAGE_DIR ...] --out OUT --label LABEL
        [--masks DIR] [--limit N] [--threads N] [--no-opt] [--simsimd-serial]
        [--only PAIRS_JSON --save-full]

Pass 1 writes ``OUT/LABEL/report.json`` with digests only. Pass 2 replays the
pairs listed in ``PAIRS_JSON``, writes ``OUT/LABEL/report_only.json`` and saves
full arrays under ``OUT/LABEL/full/`` for ``compare.py``.
"""

import argparse
import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import simsimd

CROP = {"height": 128, "width": 128}  # the smallest COCO image is 150 x 200
# Arguments required by transforms that have no usable defaults.
OVERRIDES = {
    "CenterCrop": CROP,
    "RandomCrop": CROP,
    "Crop": {"x_max": 128, "y_max": 128},
    "CropAndPad": {"percent": (-0.1, 0.1)},
    "GridElasticDeform": {"num_grid_xy": (4, 4), "magnitude": 10},
    "LongestMaxSize": {"max_size": 512},
    "SmallestMaxSize": {"max_size": 300},
    "CropNonEmptyMaskIfExists": CROP,
    "RandomResizedCrop": {"size": (320, 320)},
    "RandomSizedCrop": {"min_max_height": (96, 192), "size": (256, 256)},
    "Resize": {"height": 333, "width": 333},
    "PadIfNeeded": {"min_height": 700, "min_width": 700},
    "RandomGridShuffle": {"grid": (3, 3)},
}
# Transforms that need inputs this probe does not supply.
SKIP = {
    "AtLeastOneBBoxRandomCrop",
    "BBoxSafeRandomCrop",
    "RandomCropNearBBox",
    "RandomSizedBBoxSafeCrop",
    "FDA",
    "HistogramMatching",
    "PixelDistributionAdaptation",
    "Mosaic",
    "OverlayElements",
    "TextImage",
    "Lambda",
    "ConstrainedCoarseDropout",
    "MaskDropout",
    "FromFloat",
    "ToFloat",
    "Normalize",
    "ToRGB",
    "NoOp",
    "Transform3D",
    "CenterCrop3D",
    "CoarseDropout3D",
    "Pad3D",
    "PadIfNeeded3D",
    "RandomCrop3D",
    "CubicSymmetry",
}
COMPOSITES = {
    "repo_photometric": [  # conf/augmentation/coco_animals_detection_augmented.yaml
        ("Downscale", {"scale_range": (0.25, 0.5), "p": 0.4}),
        (
            "RandomBrightnessContrast",
            {"brightness_limit": (-0.35, -0.1), "contrast_limit": (-0.3, 0), "p": 0.7},
        ),
        ("GaussianBlur", {"blur_limit": (3, 7), "p": 0.4}),
    ],
    "noise_stack": [
        ("GaussNoise", {}),
        ("ISONoise", {}),
        ("MultiplicativeNoise", {}),
        ("ShotNoise", {}),
        ("SaltAndPepper", {}),
        ("AdditiveNoise", {}),
    ],
    "weather_stack": [
        ("RandomRain", {}),
        ("RandomFog", {}),
        ("RandomSnow", {}),
        ("RandomShadow", {}),
        ("RandomSunFlare", {}),
        ("Spatter", {}),
    ],
    "distortion_stack": [
        ("ElasticTransform", {}),
        ("GridDistortion", {}),
        ("OpticalDistortion", {}),
        ("PiecewiseAffine", {}),
        ("ThinPlateSpline", {}),
    ],
    "geometric_stack": [
        ("Affine", {"rotate": (-20, 20), "scale": (0.8, 1.2)}),
        ("Perspective", {"scale": (0.02, 0.06)}),
        ("Resize", {"height": 640, "width": 640}),
        ("HueSaturationValue", {}),
    ],
}


def transform_names() -> list[str]:
    """Return every 2D image or dual transform the probe can run alone."""
    from albumentations.core.transforms_interface import (
        DualTransform,
        ImageOnlyTransform,
    )

    names = []
    for name in dir(A):
        cls = getattr(A, name)
        if (
            isinstance(cls, type)
            and issubclass(cls, (DualTransform, ImageOnlyTransform))
            and cls not in (DualTransform, ImageOnlyTransform)
            and name not in SKIP
        ):
            names.append(name)
    return sorted(names)


def recipes() -> dict[str, list[tuple[str, dict]]]:
    """Return single-transform recipes followed by composite recipes."""
    single = {
        f"single_{name}": [(name, OVERRIDES.get(name, {}))]
        for name in transform_names()
    }
    return {**single, **COMPOSITES}


def build(ops: list[tuple[str, dict]]) -> A.Compose:
    """Build a pipeline with every op forced on unless the op sets ``p``."""
    transforms = [getattr(A, name)(**{"p": 1.0, **kwargs}) for name, kwargs in ops]
    return A.Compose(transforms, save_applied_params=True)


def item_seed(recipe: str, item_id: str) -> int:
    """Derive a per-item seed that does not depend on item order."""
    digest = hashlib.sha256(f"0\x00{recipe}\x00{item_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def digest(array: np.ndarray) -> str:
    """Hash an array's dtype, shape and bytes."""
    header = f"{array.dtype}|{array.shape}|".encode()
    return hashlib.sha256(header + np.ascontiguousarray(array).tobytes()).hexdigest()


def jsonable(value):
    """Convert applied parameters to stable JSON values."""
    if isinstance(value, np.ndarray):
        # Vectorised equivalents of the scalar rules below; large arrays are slow per element.
        if np.issubdtype(value.dtype, np.floating):
            return np.round(value.astype(np.float64), 9).tolist()
        if np.issubdtype(value.dtype, np.integer) or value.dtype == np.bool_:
            return value.tolist()
        return jsonable(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(np.float64(value).round(9))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (int, str, bool, type(None))):
        return value
    return type(value).__name__


def synthetic_mask(shape: tuple[int, int]) -> np.ndarray:
    """Draw a fixed two-class mask for images without annotations."""
    height, width = shape
    mask = np.zeros((height, width), np.uint8)
    cv2.ellipse(
        mask, (width // 2, height // 2), (width // 4, height // 3), 15, 0, 360, 1, -1
    )
    cv2.rectangle(mask, (width // 10, height // 10), (width // 3, height // 4), 2, -1)
    return mask


def load_items(dirs: list[Path], masks: Path | None, limit: int | None):
    """Yield ``(item_id, image, mask)`` in a fixed order."""
    paths = sorted(p for d in dirs for p in d.glob("*.jpg"))
    for path in paths[:limit]:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        mask_path = masks / f"{path.stem}.png" if masks else None
        if mask_path is not None and mask_path.is_file():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        else:
            mask = synthetic_mask(image.shape[:2])
        yield path.name, image, mask


def environment() -> dict:
    """Record software and hardware facts that can change outputs."""
    flags, model = "", platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith(("model name", "Processor")) and ":" in line:
                model = line.split(":", 1)[1].strip()
            if line.startswith(("flags", "Features")) and not flags:
                flags = line.split(":", 1)[1].strip()

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    return {
        "cpu_model": model,
        "machine": platform.machine(),
        "os": platform.platform(),
        "cpu_flags_sha256": hashlib.sha256(flags.encode()).hexdigest(),
        "cv2_version": cv2.__version__,
        "cv2_build_sha256": hashlib.sha256(
            cv2.getBuildInformation().encode()
        ).hexdigest(),
        "cv2_cpu_features_line": cv2.getCPUFeaturesLine(),
        "cv2_threads": cv2.getNumThreads(),
        "cv2_use_optimized": cv2.useOptimized(),
        "simsimd_capabilities": sorted(
            k for k, v in simsimd.get_capabilities().items() if v
        ),
        "numpy_cpu_features": sorted(
            k for k, v in np._core._multiarray_umath.__cpu_features__.items() if v
        ),
        "packages": {
            p: version(p)
            for p in (
                "albumentations",
                "albucore",
                "numpy",
                "scipy",
                "simsimd",
                "opencv-python",
                "opencv-python-headless",
            )
        },
        "python": platform.python_version(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--no-opt", action="store_true")
    parser.add_argument(
        "--simsimd-serial",
        action="store_true",
        help="disable SimSIMD's SIMD kernels (albucore.add_weighted uses them)",
    )
    parser.add_argument("--only", type=Path, help="JSON list of [recipe, item] pairs")
    parser.add_argument("--save-full", action="store_true")
    args = parser.parse_args()
    if args.threads is not None:
        cv2.setNumThreads(args.threads)
    if args.no_opt:
        cv2.setUseOptimized(False)
    if args.simsimd_serial:
        for capability, enabled in simsimd.get_capabilities().items():
            if enabled and capability != "serial":
                simsimd.disable_capability(capability)

    only = None
    if args.only:
        only = {tuple(pair) for pair in json.loads(args.only.read_text())}
    root = args.out / args.label
    root.mkdir(parents=True, exist_ok=True)
    items = list(load_items(args.images, args.masks, args.limit))
    report = {
        "label": args.label,
        "environment": environment(),
        "items": [i for i, _, _ in items],
        "recipes": {},
    }
    for name, ops in recipes().items():
        try:
            pipeline = build(ops)
        except Exception as error:  # noqa: BLE001 - record unsupported transforms
            report["recipes"][name] = {"error": f"build: {error}"}
            continue
        results = {}
        for item_id, image, mask in items:
            if only is not None and (name, item_id) not in only:
                continue
            pipeline.set_random_seed(item_seed(name, item_id))
            try:
                out = pipeline(image=image, mask=mask)
            except Exception as error:  # noqa: BLE001 - record unsupported transforms
                results[item_id] = {"error": f"{type(error).__name__}: {error}"[:200]}
                continue
            params = jsonable(out["applied_transforms"])
            results[item_id] = {
                "image": digest(out["image"]),
                "mask": digest(out["mask"]),
                "params": hashlib.sha256(
                    json.dumps(params, sort_keys=True).encode()
                ).hexdigest(),
            }
            if args.save_full:
                full = root / "full" / name
                full.mkdir(parents=True, exist_ok=True)
                stem = Path(item_id).stem
                np.save(full / f"{stem}.image.npy", out["image"])
                np.save(full / f"{stem}.mask.npy", out["mask"])
                (full / f"{stem}.params.json").write_text(
                    json.dumps(params, sort_keys=True)
                )
        report["recipes"][name] = {
            "ops": [[n, jsonable(k)] for n, k in ops],
            "results": results,
        }
    # Pass 2 shares the label directory with pass 1, so keep its report separate.
    path = root / ("report_only.json" if only is not None else "report.json")
    path.write_text(json.dumps(report, sort_keys=True))
    print(path)


if __name__ == "__main__":
    main()
