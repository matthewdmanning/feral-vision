"""Compare two replay_probe outputs: exact match, true pixel error, fingerprint estimate."""

import json
import math
import sys
from pathlib import Path

import numpy as np


def psnr(mse: float) -> float:
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def main(out: Path, ref: str, other: str) -> dict:
    a = json.loads((out / ref / "report.json").read_text())
    b = json.loads((out / other / "report.json").read_text())
    hw_diff = {
        k: (a["hardware"][k], b["hardware"][k])
        for k in a["hardware"]
        if a["hardware"][k] != b["hardware"][k]
    }
    summary = {
        "pair": f"{ref} vs {other}",
        "environment_differences": hw_diff,
        "recipes": {},
    }
    for recipe, data in a["recipes"].items():
        rows = []
        for item, fa in data["items"].items():
            fb = b["recipes"][recipe]["items"][item]
            stem = Path(item).stem
            ia = np.load(out / ref / "full" / recipe / f"{stem}.image.npy").astype(
                np.float64
            )
            ib = np.load(out / other / "full" / recipe / f"{stem}.image.npy").astype(
                np.float64
            )
            ma = np.load(out / ref / "full" / recipe / f"{stem}.mask.npy")
            mb = np.load(out / other / "full" / recipe / f"{stem}.mask.npy")
            diff = np.abs(ia - ib)
            ta = np.array(fa["thumb16"], dtype=np.float64)
            tb = np.array(fb["thumb16"], dtype=np.float64)
            rows.append(
                {
                    "item": item,
                    "identical": fa["image_sha256"] == fb["image_sha256"],
                    "mask_identical": fa["mask_sha256"] == fb["mask_sha256"],
                    "params_identical": fa["applied"] == fb["applied"],
                    "true_mae": round(float(diff.mean()), 4),
                    "true_max_abs": int(diff.max()),
                    "pct_pixels_changed": round(
                        float((diff.max(axis=2) > 0).mean() * 100), 3
                    ),
                    "true_psnr": round(psnr(float((diff**2).mean())), 2),
                    "thumb_mae": round(float(np.abs(ta - tb).mean()), 4),
                    "mask_pixels_changed": int((ma != mb).sum()),
                }
            )
        summary["recipes"][recipe] = {
            "identical_items": sum(r["identical"] for r in rows),
            "items": len(rows),
            "max_true_mae": max(r["true_mae"] for r in rows),
            "max_true_max_abs": max(r["true_max_abs"] for r in rows),
            "min_true_psnr": min(r["true_psnr"] for r in rows),
            "max_thumb_mae": max(r["thumb_mae"] for r in rows),
            "max_mask_pixels_changed": max(r["mask_pixels_changed"] for r in rows),
            "all_params_identical": all(r["params_identical"] for r in rows),
            "rows": rows,
        }
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1])
    result = main(out, sys.argv[2], sys.argv[3])
    (out / f"compare_{sys.argv[2]}__{sys.argv[3]}.json").write_text(
        json.dumps(result, indent=1)
    )
    print(result["pair"], "| env diffs:", list(result["environment_differences"]))
    for name, r in result["recipes"].items():
        print(
            f"  {name:11} identical {r['identical_items']}/{r['items']}  "
            f"maxMAE {r['max_true_mae']}  maxAbs {r['max_true_max_abs']}  "
            f"minPSNR {r['min_true_psnr']}  maxThumbMAE {r['max_thumb_mae']}  "
            f"maskPxChanged {r['max_mask_pixels_changed']}  params_same {r['all_params_identical']}"
        )
