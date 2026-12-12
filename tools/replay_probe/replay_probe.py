"""Rebuild fixed augmentation recipes and record per-item fingerprints.

Usage: python replay_probe.py IMAGES MASKS OUT_DIR LABEL [--threads N] [--no-opt]
Writes OUT_DIR/LABEL/report.json and full outputs (test only) under OUT_DIR/LABEL/full/.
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

RECIPES = {
    # Repository recipe: feral-vision/conf/augmentation/coco_animals_detection_augmented.yaml
    "photometric": {
        "seed": 42,
        "ops": [
            {"name": "Downscale", "scale_range": [0.25, 0.5], "p": 0.4},
            {
                "name": "RandomBrightnessContrast",
                "brightness_limit": [-0.35, -0.1],
                "contrast_limit": [-0.3, 0],
                "p": 0.7,
            },
            {"name": "GaussianBlur", "blur_limit": [3, 7], "p": 0.4},
        ],
    },
    # Stress recipe: interpolation-heavy geometric ops.
    "geometric": {
        "seed": 7,
        "ops": [
            {
                "name": "Affine",
                "rotate": [-20, 20],
                "scale": [0.8, 1.2],
                "translate_percent": [-0.05, 0.05],
                "p": 1.0,
            },
            {"name": "Perspective", "scale": [0.02, 0.06], "p": 0.7},
            {"name": "Resize", "height": 640, "width": 640, "p": 1.0},
            {"name": "HueSaturationValue", "p": 0.8},
        ],
    },
}


def item_seed(recipe_seed: int, item_id: str) -> int:
    digest = hashlib.sha256(f"{recipe_seed}\x00{item_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def array_sha(array: np.ndarray) -> str:
    header = f"{array.dtype}|{array.shape}|".encode()
    return hashlib.sha256(header + np.ascontiguousarray(array).tobytes()).hexdigest()


def build(ops):
    transforms = []
    for op in ops:
        kwargs = {k: v for k, v in op.items() if k != "name"}
        transforms.append(getattr(A, op["name"])(**kwargs))
    return A.Compose(transforms, save_applied_params=True)


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.round(6).tolist()
    if isinstance(value, (np.floating, float)):
        return round(float(value), 6)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value if isinstance(value, (int, str, bool, type(None))) else repr(value)


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def hardware():
    flags = ""
    model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") and not model:
                model = line.split(":", 1)[1].strip()
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
            if line.startswith("flags"):
                flags = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    simd = [f for f in flags.split() if f.startswith(("avx", "sse", "fma"))]
    return {
        "cpu_model": model,
        "machine": platform.machine(),
        "os": platform.platform(),
        "simd_flags": sorted(simd),
        "cpu_flags_sha256": hashlib.sha256(flags.encode()).hexdigest(),
        "cv2_version": cv2.__version__,
        "cv2_build_sha256": hashlib.sha256(
            cv2.getBuildInformation().encode()
        ).hexdigest(),
        "cv2_threads": cv2.getNumThreads(),
        "cv2_cpu_features_line": cv2.getCPUFeaturesLine(),
        "numpy_cpu_features": sorted(
            k for k, v in np._core._multiarray_umath.__cpu_features__.items() if v
        ),
        "cv2_use_optimized": cv2.useOptimized(),
        "packages": {
            p: _version(p)
            for p in (
                "albumentations",
                "albucore",
                "numpy",
                "opencv-python",
                "opencv-python-headless",
            )
        },
        "python": platform.python_version(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("label")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--no-opt", action="store_true")
    args = parser.parse_args()
    if args.threads is not None:
        cv2.setNumThreads(args.threads)
    if args.no_opt:
        cv2.setUseOptimized(False)

    root = args.out / args.label
    report = {"label": args.label, "hardware": hardware(), "recipes": {}}
    for name, recipe in RECIPES.items():
        pipeline = build(recipe["ops"])
        items = {}
        for image_path in sorted(args.images.glob("*.jpg")):
            item_id = image_path.name
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(
                str(args.masks / f"{image_path.stem}.png"), cv2.IMREAD_GRAYSCALE
            )
            pipeline.set_random_seed(item_seed(recipe["seed"], item_id))
            result = pipeline(image=image, mask=mask)
            out_image, out_mask = result["image"], result["mask"]
            full = root / "full" / name
            full.mkdir(parents=True, exist_ok=True)
            np.save(full / f"{image_path.stem}.image.npy", out_image)
            np.save(full / f"{image_path.stem}.mask.npy", out_mask)
            gray = cv2.cvtColor(out_image, cv2.COLOR_BGR2GRAY)
            thumb = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
            items[item_id] = {
                "image_sha256": array_sha(out_image),
                "mask_sha256": array_sha(out_mask),
                "shape": list(out_image.shape),
                "channel_mean": out_image.reshape(-1, 3).mean(0).round(4).tolist(),
                "channel_std": out_image.reshape(-1, 3).std(0).round(4).tolist(),
                "mask_area": int((out_mask > 0).sum()),
                "thumb16": thumb.flatten().tolist(),
                "applied": jsonable(result["applied_transforms"]),
            }
        report["recipes"][name] = {"recipe": recipe, "items": items}
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    print(root / "report.json")


if __name__ == "__main__":
    main()
