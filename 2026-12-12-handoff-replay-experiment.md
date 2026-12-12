# Handoff: augmentation replay experiment

Date: 2026-12-12
Branch: `dev/busy-johnson-48tqx0` (pushed). Last commit: `8702f9a` (work in progress).
State: **done.** Results, analysis and design updates are in
`docs/external_refs/2026-12-12-replay-sensitivity-results.md`. The text below
is the original handoff, kept for reference.

## Read first

1. `docs/external_refs/2026-12-12-data-versioning-augmentation-eval.md`:
   the recipe-ledger design this experiment tests.
2. `docs/external_refs/2026-12-12-replay-two-machine-test.md`: the first,
   small test and its results.
3. `docs/agents/project_instructions.md`: project rules.

## Why this experiment exists

The owner wants datasets identified by an exact **recipe** (parent data,
add/remove items, augmentation, seeds, package versions) plus a hashed
**certificate**. Augmented images are not stored. They are rebuilt from the
recipe when needed. Byte-identical rebuilds are *not* required. The owner
wants to know **how large** the value differences are, and what causes them.

The question: when the same recipe is replayed on other hardware or software,
which augmentations change, and by how much?

## Owner decisions (do not reopen)

- Albumentations **2.0.8 (MIT)** stays. AlbumentationsX is not used.
- Data work runs on CPU by default. Augmentation may run on a training or
  inference VM only when built for that specific run.
- Hardware is recorded, never used to refuse a rebuild.
- One user. Storage is not a constraint. No GCS Object Versioning.
- Community-standard datasets (for example COCO) are referenced, not retained.
- Free and open-source tools only. No vendor lock-in.

## What is already known (first test, 8 images, 2 recipes)

| Change | Effect on outputs |
| --- | --- |
| Repeat run, 1 vs 4 OpenCV threads | identical |
| AVX-512 → AVX2 (QEMU Haswell) | identical |
| SSE4.2 only (QEMU Nehalem), or OpenCV optimisations off | ±1 grey level, ≤ 0.02 % of pixels |
| x86-64 → ARM64 (QEMU) | ±1 grey level, ≤ 0.05 % of pixels |
| OpenCV 4.13 → 5.0 | up to ±17 grey levels, up to 35 % of pixels, masks change up to 12 px |

Sampled augmentation parameters were identical in every case.
16 × 16 thumbnails could not measure any of these differences.

Facts found since then:

- Albumentations 2.0.8 **requires** `opencv-python-headless` and calls 102
  OpenCV functions. It cannot run without OpenCV.
- `uv.lock` installs both `opencv-python` 5.0.0.93 (required by this project's
  `pyproject.toml` and by `ultralytics`) and `opencv-python-headless` 4.13.0.92
  (required by Albumentations). Both write the same `cv2` module. **The one
  installed last wins.** Reproduced both ways.
- `GaussNoise` and `AdditiveNoise` draw noise from **OpenCV's** random generator
  (`cv2.setRNGSeed`, `cv2.randn` in `albumentations/augmentations/pixel/functional.py`
  around lines 2400 and 2617). All other randomness uses NumPy's `Generator`.
  Expect these two to be the most version-sensitive.
- Albumentations 2.0.8 has **no** DataLoader-worker seed handling. Online
  augmentation must call `set_random_seed(item_seed)` per item.

## The stopped experiment

Owner's request, verbatim: "Verify the augmentations used are the most
susceptible to randomness and rounding. Consider random and noise
augmentations. Run more recipes and more images."

### Harness

`tools/replay_probe/replay_probe.py` (committed in `8702f9a`):

- Runs every 2D Albumentations transform **alone** with `p=1`
  (`single_<Name>` recipes). 25 transforms are skipped in `SKIP` because they
  need bboxes, reference images or 3D input. `OVERRIDES` supplies required
  arguments for crops and resizes.
- Runs composite recipes: `repo_photometric` (the repository recipe),
  `noise_stack`, `weather_stack`, `distortion_stack`, `geometric_stack`.
- Seeds each item with `sha256("0", recipe_name, file_name)`.
- Images without a mask file get a fixed synthetic two-class mask.
- **Pass 1** writes digests only: image, mask and applied-params SHA-256
  per (recipe, item) in `OUT/LABEL/report.json`.
- **Pass 2** (`--only PAIRS_JSON --save-full`) replays just the differing
  pairs and saves full arrays, to measure differences without storing
  everything.
- Build and run errors are recorded per recipe, not raised.

**Not done:** `tools/replay_probe/compare.py` still reads the *old* report
format (from the first test). It must be rewritten for the new format:

1. Pass 1 comparison: load two reports and list (recipe, item) pairs whose
   image, mask or params digest differs. Write them to a pairs JSON.
2. Pass 2 comparison: for those pairs, load both full arrays and report max
   absolute difference, % of pixels changed, PSNR, mask pixels changed, and
   whether params match.
3. Summarise per recipe, ranked by how many items differ and by max difference.
   That ranking answers the owner's question.

### Data

- 8 Oxford-IIIT Pet images and masks: `tests/fixtures/images/`,
  `tests/fixtures/annotations/`. The owner confirmed these are the project's
  images. `feral-vision/data/` holds only `.gitkeep` files.
- 56 COCO val2017 images (various sizes, synthetic masks), downloaded to the
  session scratchpad, which may be gone. Re-download:

```bash
mkdir -p SCRATCH/data/coco && cd SCRATCH/data/coco
for id in 139 285 632 724 776 785 802 872 885 1000 1268 1296 1353 1425 1490 \
  1503 1532 1584 1675 1761 1818 1993 2006 2149 2153 2157 2261 2299 2431 2473 \
  2532 2587 2592 2685 2923 3156 3255 3501 3553 3661 3845 3934 4134 4395 4495 \
  4765 4795 5001 5037 5060 5193 5477 5503 5529 5586 5600; do
  f=$(printf "%012d.jpg" "$id")
  curl -sf -o "$f" "http://images.cocodataset.org/val2017/$f"
done
```

### Environment setup (Linux x86-64 container, no project venv needed)

```bash
cd SCRATCH
# A: OpenCV 4.13 active (headless installed last)
uv venv -q --python 3.13 venv
VIRTUAL_ENV=$PWD/venv uv pip install -q albumentations==2.0.8 albucore==0.0.24 \
  opencv-python==5.0.0.93 opencv-python-headless==4.13.0.92 numpy==2.5.0
# OpenCV 5.0 active: install headless first, then opencv-python
uv venv -q --python 3.13 venv2
VIRTUAL_ENV=$PWD/venv2 uv pip install -q opencv-python-headless==4.13.0.92 numpy==2.5.0
VIRTUAL_ENV=$PWD/venv2 uv pip install -q opencv-python==5.0.0.93 albumentations==2.0.8 albucore==0.0.24
# check: venv/bin/python -c "import cv2;print(cv2.__version__)"  -> 4.13.0 / venv2 -> 5.0.0

# Emulated CPUs
apt-get update -qq && apt-get install -y -qq qemu-user libc6-arm64-cross \
  libstdc++6-arm64-cross libgcc-s1-arm64-cross
# ARM64 Python + wheels + sysroot with zlib
uv python install cpython-3.13-linux-aarch64-gnu
rm -f ~/.local/bin/python3.13   # the install adds an ARM shim that breaks uv; remove it
uv pip install -q --python $PWD/venv/bin/python --python-platform aarch64-manylinux_2_28 \
  --target armsite albumentations==2.0.8 albucore==0.0.24 \
  opencv-python-headless==4.13.0.92 numpy==2.5.0
mkdir -p armroot armdeb && cp -a /usr/aarch64-linux-gnu/. armroot/
curl -s -o armdeb/z.deb http://ports.ubuntu.com/ubuntu-ports/pool/main/z/zlib/zlib1g_1.3.dfsg-3.1ubuntu2_arm64.deb
dpkg-deb -x armdeb/z.deb armdeb/x && cp -a armdeb/x/usr/lib/aarch64-linux-gnu/libz.so* armroot/lib/
```

### Runs to do

`P=tools/replay_probe/replay_probe.py`, `F=tests/fixtures`,
`ARMPY=~/.local/share/uv/python/cpython-3.13*-linux-aarch64-gnu/bin/python3.13`.

| Label | Command (add `$F/images SCRATCH/data/coco --masks $F/annotations --out OUT --label LABEL`) |
| --- | --- |
| `A_default` | `venv/bin/python -I $P …` |
| `A_repeat` | same as above |
| `A_1thread` | `… --threads 1` |
| `A_noopt` | `… --no-opt` |
| `A_cv2v5` | `venv2/bin/python -I $P …` |
| `B_haswell` | `qemu-x86_64 -cpu Haswell venv/bin/python -I $P … --limit 16` |
| `C_nehalem` | `qemu-x86_64 -cpu Nehalem venv/bin/python -I $P … --limit 16` |
| `D_arm64` | `QEMU_LD_PREFIX=armroot PYTHONPATH=armsite qemu-aarch64 $ARMPY -P -s $P … --limit 16` |

Notes:

- Time one native run first. The stopped run did not report a duration.
  About 90 recipes × 64 images ≈ 5,800 items per run.
- Emulation is roughly 5–10× slower. That is why emulated runs use `--limit 16`.
  Compare them only against the same first 16 items of `A_default`.
- `-I` ignores `PYTHONPATH`. The ARM run needs `-P -s` instead.
- Run long jobs in the background and check their output files.
- Possible extra axis: NumPy version (for example 2.2.x vs 2.5.0). NumPy does
  not guarantee `Generator` streams stay the same across versions.

## Deliverable

Add the results to `docs/external_refs/2026-12-12-replay-two-machine-test.md`
(or a new dated doc that it links to):

- Transforms ranked by sensitivity, per axis (threads, SIMD, CPU, ARM, OpenCV).
- Explicit verdict on `GaussNoise`, `AdditiveNoise`, the other noise
  transforms, weather transforms and distortion transforms.
- Whether the repository's own recipe (`repo_photometric`) is sensitive.
- Transforms that failed to build or run, with their errors.
- Limits: emulated CPUs, synthetic COCO masks, sample size.

Then update the stop rule and fingerprint advice in
`docs/external_refs/2026-12-12-data-versioning-augmentation-eval.md` if the
results change them.

## Open decisions for the owner

Settled 2026-12-12: see section 7 of the results document.

1. Which OpenCV to keep. Albumentations needs the headless 4.13 package.
   `ultralytics` and `pyproject.toml` ask for `opencv-python` 5.0. A uv
   dependency override could unify them (unverified).
2. Whether a real second machine (a GCP VM or the owner's computer) should
   confirm the emulated results. This session had no cloud credentials.

## Do not

- Do not commit downloaded images or probe output. They stay in the scratchpad.
- Do not use AlbumentationsX or change Albumentations from 2.0.8.
- Do not enable GCS Object Versioning or create cloud resources without asking.
