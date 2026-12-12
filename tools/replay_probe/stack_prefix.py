"""Save every prefix of a composite recipe so a difference can be traced to one stage.

Compose samples each transform in order from one generator, so the first ``k``
ops of a recipe, seeded the same way, reproduce the recipe's intermediate after
stage ``k``. Run this on two machines, then compare the saved arrays::

    python stack_prefix.py IMAGE --recipe weather_stack --out DIR
    python stack_prefix.py --compare DIR_A DIR_B
"""

import argparse
from pathlib import Path

import numpy as np

import replay_probe as probe


def save_prefixes(image_path: Path, recipe: str, out: Path) -> None:
    """Write the output of each recipe prefix for one image.

    Parameters
    ----------
    image_path : Path
        Input image; its mask comes from :func:`replay_probe.synthetic_mask`.
    recipe : str
        Composite recipe name in :data:`replay_probe.COMPOSITES`.
    out : Path
        Directory for ``NN_<OpName>.npy`` files.
    """
    out.mkdir(parents=True, exist_ok=True)
    image = probe.cv2.imread(str(image_path), probe.cv2.IMREAD_COLOR)
    mask = probe.synthetic_mask(image.shape[:2])
    ops = probe.COMPOSITES[recipe]
    for k in range(1, len(ops) + 1):
        pipeline = probe.build(ops[:k])
        pipeline.set_random_seed(probe.item_seed(recipe, image_path.name))
        result = pipeline(image=image, mask=mask)["image"]
        np.save(out / f"{k:02d}_{ops[k - 1][0]}.npy", result)


def compare(dir_a: Path, dir_b: Path) -> None:
    """Print the largest pixel difference and share changed after each stage.

    Parameters
    ----------
    dir_a, dir_b : Path
        Outputs of :func:`save_prefixes` from two machines.
    """
    for path in sorted(dir_a.glob("*.npy")):
        a = np.load(path).astype(np.int16)
        b = np.load(dir_b / path.name).astype(np.int16)
        diff = np.abs(a - b)
        changed = diff.reshape(*diff.shape[:2], -1).any(axis=2).mean() * 100
        print(f"{path.stem:28} max {diff.max():3d}  changed {changed:7.3f}%")


def main() -> None:
    """Parse arguments and save prefixes or compare them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--recipe", default="weather_stack")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("DIR_A", "DIR_B"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        save_prefixes(args.image, args.recipe, args.out)


if __name__ == "__main__":
    main()
