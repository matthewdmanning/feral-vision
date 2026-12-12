# Replay test: same recipe on different machines

Date: 2026-12-12. Tests the recipe-ledger design in
`2026-12-12-data-versioning-augmentation-eval.md`. Harness:
`tools/replay_probe/replay_probe.py` and `tools/replay_probe/compare.py`.

**Extended by `2026-12-12-replay-sensitivity-results.md`**: every 2D
transform, 64 images and 14 axes. Where the two disagree, that document wins.
The harness and `compare.py` commands below have since changed; use the
commands in that document.

## 1. Result

- **Hardware barely matters.** Across CPU generations and across x86 and ARM,
  outputs differ by at most **1 grey level** on at most **0.05 %** of pixels.
  PSNR stays ≥ 85 dB. Masks are identical. Sampled augmentation parameters
  are identical everywhere.
- **The OpenCV version matters far more.** OpenCV 4.13 vs 5.0 on
  the same machine changes geometric outputs by up to **17 grey levels** on
  up to **35 %** of pixels (PSNR 51 dB). Masks change by up to 12 pixels.
- **The lockfile allows either OpenCV version.** `uv.lock` installs both
  `opencv-python` 5.0.0.93 and `opencv-python-headless` 4.13.0.92. Both
  write the same `cv2` module. Whichever installs last wins. This was
  reproduced: two install orders gave 4.13.0 and 5.0.0.
- **16 × 16 thumbnails cannot measure these differences.** Downscaling
  averages them away. They show 0.00 for ±1 changes and 0.05 for the
  17-level changes. Larger thumbnails do not help (64 × 64: 0.08).

## 2. Method

- Data: the 8 Oxford-IIIT Pet images and masks in `tests/fixtures/images/`
  and `tests/fixtures/annotations/`. `feral-vision/data/` holds only
  `.gitkeep` files; the owner confirmed these 8 are the data set.
- Recipes:
  - `photometric`: the repository's
    `conf/augmentation/coco_animals_detection_augmented.yaml`
    (Downscale, RandomBrightnessContrast, GaussianBlur).
  - `geometric`: a stress recipe of Affine, Perspective, Resize 640 and
    HueSaturationValue. It exercises interpolation.
- Seeds: per item, `sha256(recipe_seed ‖ file name)`, as the design proposes.
- Software: Python 3.13, Albumentations 2.0.8, albucore 0.0.24, NumPy 2.5.0,
  OpenCV as stated per run. Same versions as `uv.lock`.
- Reference run **A**: this container. Intel Xeon @ 2.30 GHz, AVX-512
  (including `avx512_fp16`), 4 CPUs, OpenCV 4.13.0.
- No second physical machine was reachable. There were no cloud credentials
  and no attached computer. Other CPUs were emulated with QEMU 8.2.2 user
  mode. OpenCV and NumPy detect CPU features through the emulated CPUID, so
  they pick the matching code paths. Emulation is not real silicon; see
  section 5.

## 3. Runs

| Run | What differs from A | How |
| --- | --- | --- |
| A repeat | nothing | second run |
| A 1 thread | OpenCV threads 4 → 1 | `cv2.setNumThreads(1)` |
| A no-opt | OpenCV SIMD paths off | `cv2.setUseOptimized(False)` |
| A OpenCV 5 | OpenCV 4.13.0 → 5.0.0 | other install order |
| B Haswell | AVX-512 → AVX2 only | `qemu-x86_64 -cpu Haswell` |
| C Nehalem | SSE4.2 only, no AVX | `qemu-x86_64 -cpu Nehalem` |
| D ARM64 | x86-64 → aarch64, NEON | `qemu-aarch64`, aarch64 wheels |

## 4. Measurements against A

8 items per recipe. "Max Δ" is the largest absolute pixel difference (0–255).

| Run | Recipe | Identical items | Max Δ | Max % pixels changed | Min PSNR (dB) | Mask pixels changed | Sampled params same |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A repeat | both | 8/8, 8/8 | 0 | 0 | ∞ | 0 | yes |
| A 1 thread | both | 8/8, 8/8 | 0 | 0 | ∞ | 0 | yes |
| A no-opt | geometric | 2/8 | 1 | 0.018 | 90.3 | 0 | yes |
| A no-opt | photometric | 7/8 | 1 | 0.001 | 105.1 | 0 | yes |
| **A OpenCV 5** | **geometric** | **0/8** | **17** | **34.6** | **51.0** | **12** | yes |
| A OpenCV 5 | photometric | 8/8 | 0 | 0 | ∞ | 0 | yes |
| B Haswell | both | 8/8, 8/8 | 0 | 0 | ∞ | 0 | yes |
| C Nehalem | geometric | 2/8 | 1 | 0.018 | 90.3 | 0 | yes |
| C Nehalem | photometric | 7/8 | 1 | 0.001 | 105.1 | 0 | yes |
| D ARM64 | geometric | 2/8 | 1 | 0.051 | 85.6 | 0 | yes |
| D ARM64 | photometric | 8/8 | 0 | 0 | ∞ | 0 | yes |

Thumbnail mean absolute error against the true difference:

| Run (geometric) | True max Δ | 16 × 16 | 32 × 32 | 64 × 64 |
| --- | --- | --- | --- | --- |
| A OpenCV 5 | 17 | 0.051 | 0.057 | 0.079 |
| D ARM64 | 1 | 0.000 | 0.000 | 0.000 |
| C Nehalem | 1 | 0.000 | 0.000 | 0.000 |

## 5. Limits

- Emulated CPUs, not real ones. QEMU runs the same instruction semantics;
  it does not reproduce microcode or silicon errata. Rerun on one real
  second machine before trusting the numbers fully. The harness runs
  anywhere with the pinned packages.
- 8 images, 2 recipes. Other ops (for example elastic transforms or
  CLAHE) may behave differently.
- AVX-512 vs AVX2 gave identical output here. That may be specific to these ops.

## 6. What this changes in the design

1. **Pin one OpenCV.** Remove `opencv-python` 5.0.0.93 or
   `opencv-python-headless` 4.13.0.92 from the dependencies. Albumentations
   needs the headless package. Until then, the `cv2` in an image depends on
   install order. This also affects training and inference today.
2. **Certificates record the runtime OpenCV version and build hash**, read
   from `cv2` at build time, not from `uv.lock`.
3. **Hardware differences are negligible.** Record hardware for the report.
   Do not refuse a rebuild on other hardware.
4. **Value report measures.** Keep: SHA-256 per item (exact match), exact
   annotations (mask and box deltas), and sampled parameters. Replace the
   thumbnail with numbers that survive averaging: a 256-bin histogram per
   channel (1.5 KB per item). Exact pixel-level differences need both full
   images. For an audit, rebuild on the reference hardware and compare
   directly with `compare.py`.
5. **Proposed stop rule:** stop when annotations or the item set differ, or
   when the runtime OpenCV version differs from the certificate. Otherwise
   report and continue. Hardware-only differences stay at ±1 grey level.

## 7. Reproduce

```bash
# reference machine
python tools/replay_probe/replay_probe.py tests/fixtures/images tests/fixtures/annotations OUT A
# second machine: same command, label B; copy OUT/B back next to OUT/A
python tools/replay_probe/compare.py OUT A B
```
