# Replay sensitivity: which augmentations change across machines and builds

Date: 2026-12-12. Broadens the first test in
`2026-12-12-replay-two-machine-test.md` from 2 recipes and 8 images to every
2D Albumentations 2.0.8 transform, 5 stacks and 64 images, across 14 axes.
It tests the recipe-ledger design in
`2026-12-12-data-versioning-augmentation-eval.md`.

Generated outputs are in `2026-12-12-replay-sensitivity/`. The scripts that
produced them are in `tools/replay_probe/`. Numbers below are copied from
`summary.csv` and `sensitivity.md` in that folder.

## 1. Answer

- **Sampled random values never changed.** On every axis, every scalar a
  transform drew (angles, scales, crop boxes, noise strengths) was identical.
  Only arrays *computed* from those draws (displacement maps, plasma patterns,
  spatter drops) changed, by at most 7 × 10⁻⁶ relative. That is float32
  rounding.
- **Most transforms are fully stable.** 59 of 97 recipes gave byte-identical
  images, masks and parameters on all 14 axes. These include **`GaussNoise`,
  `AdditiveNoise`**, `MultiplicativeNoise`, `SaltAndPepper`, every flip, crop,
  pad, resize and dropout, `Affine`, `RandomRain`, `RandomShadow`, `Downscale`,
  `RandomBrightnessContrast` and `ImageCompression`.
- **The usual size of a difference is 1 to 8 grey levels.** Of the 38
  recipes that changed on any axis, 16 never exceed 1 grey level and 34 never
  exceed 8 (ignoring the `-cpu max` fault below). The other four are
  `ShotNoise`, `noise_stack`, `weather_stack` and `geometric_stack`.
- **Large differences come from thresholds and discrete sampling, not from
  hardware.** A ±1 change becomes a large one when a later step compares it to
  a threshold, or draws a Poisson count from it:
  - `ShotNoise` (and `noise_stack`): up to **231** grey levels, on at most
    **0.02 %** of pixels.
  - `weather_stack` on ARM: up to **190** grey levels. `RandomFog` changes
    21 % of pixels by 1 level; `RandomSnow` then brightens pixels whose
    lightness crosses its threshold.
- **Library versions matter more than CPUs.** OpenCV 4.13 → 5.0 changes 13
  recipes (rotations, warps, distortions, `ChromaticAberration`) on **every**
  item: up to 27 grey levels, typically 30–56 % of pixels (4 % for
  `ElasticTransform`), and masks by up to 8 pixels. `Affine` did not change. NumPy 2.5 → 2.2 changes
  only `PlasmaBrightnessContrast`, by 1 level.
- **The repository's own recipe (`repo_photometric`) is insensitive.** At
  most 1 grey level on at most 0.002 % of pixels, on 3 of 14 axes. Masks
  never change.
- **One fault, not a rounding difference.** Under `qemu-aarch64 -cpu max`,
  a 2 × 3 float32 matrix product returned zeros, so `HEStain` output was
  wrong on every item (255 levels, 100 % of pixels). Realistic ARM CPU models
  (Neoverse-N1, Neoverse-V1) gave 1 level. The emulator or an OpenBLAS kernel
  selected only under that CPU model is at fault; it is not resolved here.
  `tools/replay_probe/matmul_check.py` checks any machine for it.

![Share of items that differ and largest pixel difference, per recipe and axis](2026-12-12-replay-sensitivity/sensitivity_heatmap.png)

Rows are recipes that changed on at least one axis, most sensitive first.
Columns are axes; the number in brackets is how many items each compared.
The full table with mask and parameter counts is
[`sensitivity.md`](2026-12-12-replay-sensitivity/sensitivity.md).

## 2. Where differences come from

Four independent CPU-dispatch layers sit under Albumentations. Each was
switched off on its own on the reference machine to attribute differences.

| Layer | Switch used | What it changes (vs. reference) |
| --- | --- | --- |
| OpenCV runtime dispatch (AVX, AVX2, AVX-512 kernels) | `OPENCV_CPU_DISABLE` (`A_cvsse`) | 21 recipes, ±1–6 levels: blurs, sharpen, colour jitter, HSV, snow, gravel, plasma, `repo_photometric` |
| OpenCV `setUseOptimized` (IPP and optimised paths) | `--no-opt` (`A_noopt`) | the same 21 plus `ThinPlateSpline`, `ZoomBlur`, `ShotNoise`, `noise_stack` (via `cv2.pow`) |
| OpenBLAS kernel choice (Haswell, SkylakeX, Neoverse...) | `OPENBLAS_CORETYPE=NEHALEM` (spot check) | `ThinPlateSpline` (all items, ±8 levels) and `HEStain` (±1) |
| SimSIMD kernels (albucore's `add_weighted`) | `--simsimd-serial` (`A_simsimd`) | `RandomSunFlare` and `weather_stack`: ±3–4 levels on up to 92 % of pixels |
| NumPy SIMD dispatch | `NPY_DISABLE_CPU_FEATURES` (`A_npybase`) | `HEStain` only, ±1 level |
| glibc libm FMA variants | `GLIBC_TUNABLES` (`A_nofma`) | nothing |
| OpenCV threads 4 → 1 | `--threads 1` | nothing |

Together these explain most emulated-CPU results. Haswell (AVX2, no
AVX-512) differs on 7 recipes: where SimSIMD or OpenBLAS pick a different
kernel (`RandomSunFlare`, `weather_stack`, `ThinPlateSpline`,
`distortion_stack`), plus `Defocus`, `RingingOvershoot` and `noise_stack`. These three most
likely come from OpenCV's AVX2 and AVX-512 kernels rounding differently; that
was not isolated. Nehalem (SSE4.2
only) differs on 24 recipes, close to the union of the OpenCV, OpenBLAS and
SimSIMD sets. ARM differs on 24 recipes and adds `CLAHE`,
`ChromaticAberration` and `RandomFog`, which no x86 CPU axis changes.

### Threshold amplification in stacks

`tools/replay_probe/stack_prefix.py` saves every prefix of a stack, so a
difference can be traced to a stage. For `weather_stack` on
`000000000139.jpg`, x86 reference vs. ARM Neoverse-N1:

| After stage | Largest difference | Pixels changed |
| --- | --- | --- |
| 1 RandomRain | 0 | 0 % |
| 2 RandomFog | 1 | 21.4 % |
| 3 RandomSnow | 191 | 16.4 % |
| 4 RandomShadow | 191 | 16.3 % |
| 5 RandomSunFlare | 190 | 51.0 % |
| 6 Spatter | 190 | 47.0 % |

`RandomSnow` alone on ARM changes at most 1 level. Fed an input that is 1
level off, it flips pixels across its lightness threshold. (No figure: the
large cases are COCO images, which are not committed.)

`ShotNoise` behaves the same way: `cv2.pow` output differs in the last bit,
and `Generator.poisson` then draws a different count for a few pixels. After
the inverse gamma, one count at low intensity is up to 202 levels. The figure
shows `noise_stack` on a fixture image: one short run of pixels differs, by up
to 205 levels.

![noise_stack with OpenCV optimisations off](2026-12-12-replay-sensitivity/example_A_noopt_noise_stack.png)

## 3. Verdicts the handoff asked for

| Group | Verdict |
| --- | --- |
| `GaussNoise`, `AdditiveNoise` | **Identical on all 14 axes**, including OpenCV 5.0 and ARM. They seed OpenCV's RNG (`cv2.setRNGSeed`, `cv2.randn`), and that stream did not change. The handoff expected these to be the most sensitive; they are not. |
| Other noise | `MultiplicativeNoise`, `SaltAndPepper`: identical. `ISONoise`: ±1 on 2 of 64 items with OpenCV optimisations off. **`ShotNoise`: the most sensitive noise op**: up to 202 levels on ≤ 0.007 % of pixels (OpenCV optimisations, ARM). `noise_stack`: up to 231 levels on ≤ 0.02 % of pixels. |
| Weather | `RandomRain`, `RandomShadow`: identical. `RandomFog`: ±1 on ARM. `RandomSnow`, `RandomGravel`: ±1–6 (OpenCV dispatch). `RandomSunFlare`: ±4 on up to 92 % of pixels (SimSIMD). `Spatter`: computed drops differ in the last bit, image ±1. **`weather_stack`: ±3 on x86, up to 190 on ARM** (threshold amplification, section 2). |
| Distortion | **`ThinPlateSpline`: ±8 levels on every item** on every CPU axis (OpenBLAS). `ElasticTransform`: maps differ in the last bit, image identical on CPU axes. `GridDistortion`, `OpticalDistortion`, `PiecewiseAffine`: identical across CPUs. `GridElasticDeform`: ±3 on 3 of 16 ARM items. All four: **±5–6 levels on every item across OpenCV versions**. `distortion_stack`: ±8 levels, masks up to 4 pixels. |
| `repo_photometric` | **Insensitive**: ±1 on ≤ 0.002 % of pixels on 3 axes (OpenCV dispatch or optimisations), identical on ARM, OpenCV 5.0 and NumPy 2.2. |
| Failed to build or run | **None.** Four transforms (`CropAndPad`, `GridElasticDeform`, `LongestMaxSize`, `SmallestMaxSize`) first failed to build because they have required arguments; the harness now supplies them. Crops were reduced to 128 px because the smallest COCO image is 150 × 200. `errors.csv` is empty. |

Masks change only through geometric resampling: `geometric_stack` up to 8
pixels (OpenCV 5.0), `Rotate` 4, `ShiftScaleRotate` 3, `SafeRotate`,
`ThinPlateSpline` 2, `GridElasticDeform`, `Perspective` 1. Most of these are
OpenCV 5.0 only. On CPU axes the worst is `distortion_stack`, 4 pixels on
Nehalem.

## 4. Method

- **Data**: 8 Oxford-IIIT Pet images with their masks
  (`tests/fixtures/`), plus 56 COCO val2017 images (150 × 200 to 640 × 640)
  with a fixed synthetic two-class mask. Emulated runs use the first 16 items
  in path order: the 8 pets, then the first 8 COCO images.
- **Recipes**: 92 single-transform recipes (every 2D image or dual transform
  in 2.0.8, each alone with `p=1`; 25 that need boxes, reference images or 3D
  input are skipped) and 5 stacks: `repo_photometric` (the repository recipe),
  `noise_stack`, `weather_stack`, `distortion_stack`, `geometric_stack`.
- **Seeds**: per item, `sha256("0", recipe, file name)`.
- **Software**: Python 3.13, Albumentations 2.0.8, albucore 0.0.24, SimSIMD
  6.5.16, NumPy 2.5.0, SciPy 1.18.1, OpenCV 4.13.0 headless.
- **Reference (`A_default`)**: this container, Intel Xeon 2.30 GHz with
  AVX-512, 4 OpenCV threads.
- **Axes** (each compared against the reference; run details in
  [`environments.md`](2026-12-12-replay-sensitivity/environments.md)):

| Axis | What differs |
| --- | --- |
| `A_repeat` | nothing (second run) |
| `A_1thread` | OpenCV threads 4 → 1 |
| `A_noopt` | `cv2.setUseOptimized(False)` |
| `A_cvsse` | OpenCV dispatch limited to SSE4.2 (`OPENCV_CPU_DISABLE`) |
| `A_npybase` | NumPy dispatch limited to its x86-64-v2 baseline |
| `A_nofma` | glibc FMA, AVX2 and AVX-512 variants off (`GLIBC_TUNABLES`) |
| `A_simsimd` | SimSIMD serial kernels only |
| `A_numpy22` | NumPy 2.5.0 → 2.2.6 |
| `A_cv2v5` | OpenCV 4.13.0 → 5.0.0 (the other install order of `uv.lock`) |
| `B_haswell` | `qemu-x86_64 -cpu Haswell` (AVX2, no AVX-512) |
| `C_nehalem` | `qemu-x86_64 -cpu Nehalem` (SSE4.2, no AVX) |
| `D_arm64_n1` | `qemu-aarch64 -cpu neoverse-n1` (NEON; Graviton2, Ampere Altra class) |
| `D_arm64_v1` | `qemu-aarch64 -cpu neoverse-v1` (NEON + SVE; Graviton3 class) |
| `D_arm64` | `qemu-aarch64 -cpu max` (every feature QEMU 8.2 emulates) |

- **Metrics**: pass 1 hashes each output image, mask and applied-parameter
  set (SHA-256). Pass 2 replays only the items that differ and saves full
  arrays. `compare.py analyse` then measures, per item: largest absolute
  pixel difference, mean absolute error, share of pixels changed, PSNR
  (`skimage.metrics.peak_signal_noise_ratio`), mask pixels changed, and, per
  differing parameter field, largest absolute and relative difference.
  Per recipe and axis it reports how many items differ and the worst value.
  Recipes are ranked by the summed share of differing items across axes,
  then by the largest pixel difference.

![Largest relative difference of each differing parameter field](2026-12-12-replay-sensitivity/parameter_drift.png)

Other examples, generated by `compare.py examples` (fixture images only):
[OpenCV 5.0 `geometric_stack`](2026-12-12-replay-sensitivity/example_A_cv2v5_geometric_stack.png),
[Nehalem `RandomSunFlare`](2026-12-12-replay-sensitivity/example_C_nehalem_single_RandomSunFlare.png),
[ARM `-cpu max` `HEStain`](2026-12-12-replay-sensitivity/example_D_arm64_single_HEStain.png).

## 5. Limits

- **Emulated CPUs.** QEMU 8.2.2 user mode, not silicon. Libraries pick code
  paths from the emulated CPUID, so dispatch effects are real; instruction
  results are QEMU's. The `-cpu max` matrix fault shows emulation can also be
  wrong. A real ARM machine and a real pre-AVX-512 x86 machine should confirm
  the ARM and Haswell rows before they are trusted fully.
- **16 items on emulated axes**, 64 on native ones. A recipe marked identical
  on an emulated axis was identical on those 16 only.
- **Synthetic masks on COCO images.** Mask results for COCO items measure
  geometric resampling of a simple ellipse and rectangle, not real outlines.
- **One seed per (recipe, item).** Different seeds draw different parameters;
  a recipe identical here could differ at other parameter values near a
  threshold.
- **Default arguments.** Each transform ran with defaults plus the minimum
  overrides needed to build. Other arguments (for example other noise types)
  were not explored.
- **The `-cpu max` fault is not attributed** between QEMU and OpenBLAS. It is
  reported as an emulation fault because both realistic ARM CPU models are
  correct.

## 6. What this changes in the design

Applied to `2026-12-12-data-versioning-augmentation-eval.md` (sections 4.6
and 9) in the same change.

1. **Stop rule.** Stop on a differing item set, differing labels, a
   different runtime OpenCV version, or differing sampled scalar
   parameters. Scalars never differed here, so a difference means a bug or a
   changed library. Masks need a tolerance, not exact match: geometric
   resampling moved up to 4 mask pixels across CPUs (`distortion_stack`,
   Nehalem). Do not stop on pixel differences by default; report them.
2. **Certificate fields.** Record the versions of every package with its own
   CPU dispatch: OpenCV (version and build hash), NumPy, SimSIMD, and the
   OpenBLAS core type NumPy selected. Record the CPU's ISA level. Thread
   count does not need to be recorded for reproducibility.
3. **Fingerprint.** Store applied parameters as two parts: the sampled
   scalars (exact-match field) and a hash of computed arrays (drift only).
   Per-channel histograms stay; they catch the ±1 changes. Add the share of
   pixels whose value differs and the largest difference to the value report:
   ShotNoise-type changes are large but very sparse, and a histogram alone
   hides them.
4. **Recipes to flag.** Mark `ShotNoise`, and any stack with a
   threshold-based op (`RandomSnow`, `RandomGravel`, `Solarize`, `Posterize`)
   after another op, as "sparse large differences expected". A tolerance on
   the largest difference alone would stop these recipes needlessly.
5. **Pin one OpenCV**: still required. OpenCV 5.0 changes 13 recipes on
   every item.

## 7. Decisions

The two open decisions from the handoff are settled by this data.

1. **Keep `opencv-python-headless` 4.13; drop `opencv-python` 5.0.**
   - Albumentations 2.0.8 and albucore require the headless package, and
     they call 102 OpenCV functions. 5.0 is the one change here that moves
     13 recipes on every item, masks included.
   - `ultralytics` and `pyproject.toml` need only the `cv2` module, which
     the headless package provides; servers and VMs need no GUI build.
   - To apply: remove `opencv-python==5.0.0.93` from `pyproject.toml`; add
     `[tool.uv] override-dependencies = ["opencv-python; sys_platform == 'never'"]`
     so `ultralytics` no longer pulls it; run `uv lock` and check that only
     `opencv-python-headless` remains. This changes the training image, so
     it is a separate change, not made here.
2. **No separate real-machine test before adopting the design.**
   - Hardware is recorded and never refuses a rebuild, so emulation errors
     cannot block anything; they can only mislabel a report.
   - The emulated ARM results match on two realistic CPU models, and every
     x86 difference was reproduced natively by switching one dispatch layer
     off.
   - The first replay on a GCP VM serves as the check: run
     `matmul_check.py` there, and `compare.py` against a reference build of
     the same recipe.

## 8. Reproduce

Environment set-up (Linux x86-64; paths relative to a scratch directory
`$WORK`):

```bash
export WORK=/path/to/scratch && cd "$WORK"
uv venv -q --python 3.13 venv          # OpenCV 4.13 active: headless installed last
VIRTUAL_ENV=$PWD/venv uv pip install -q albumentations==2.0.8 albucore==0.0.24 \
  opencv-python==5.0.0.93 opencv-python-headless==4.13.0.92 numpy==2.5.0
uv venv -q --python 3.13 venv2         # OpenCV 5.0 active
VIRTUAL_ENV=$PWD/venv2 uv pip install -q opencv-python-headless==4.13.0.92 numpy==2.5.0
VIRTUAL_ENV=$PWD/venv2 uv pip install -q opencv-python==5.0.0.93 albumentations==2.0.8 albucore==0.0.24
uv venv -q --python 3.13 venv3         # NumPy 2.2
VIRTUAL_ENV=$PWD/venv3 uv pip install -q albumentations==2.0.8 albucore==0.0.24 \
  opencv-python==5.0.0.93 opencv-python-headless==4.13.0.92 numpy==2.2.6
VIRTUAL_ENV=$PWD/venv3 uv pip install -q --reinstall-package opencv-python-headless \
  opencv-python-headless==4.13.0.92
uv venv -q --python 3.13 venv_an       # analysis only
VIRTUAL_ENV=$PWD/venv_an uv pip install -q numpy==2.5.0 pandas==2.3.3 \
  matplotlib==3.11.0 scikit-image==0.26.0 tabulate==0.10.0
```

QEMU, the ARM interpreter and wheels, and the COCO download are as in
`2026-12-12-handoff-replay-experiment.md` ("Environment setup" and "Data").
Set `ARMPY` to the aarch64 `python3.13` that `uv python install` placed
under `~/.local/share/uv/python/`.

Runs, pairs, replays and analysis:

```bash
R=tools/replay_probe                          # from the repository root
AXES="A_repeat A_1thread A_noopt A_cvsse A_npybase A_nofma A_simsimd A_numpy22 \
  A_cv2v5 B_haswell C_nehalem D_arm64_n1 D_arm64_v1 D_arm64"
for L in A_default $AXES; do $R/run_axis.sh $L; done          # pass 1
$WORK/venv_an/bin/python $R/compare.py pairs $WORK/out A_default $AXES
for L in A_default $AXES; do                                  # pass 2
  $R/run_axis.sh $L --only $WORK/out/pairs/$L.json --save-full
done
$WORK/venv_an/bin/python $R/compare.py analyse $WORK/out A_default $AXES \
  --report docs/external_refs/2026-12-12-replay-sensitivity
$WORK/venv_an/bin/python $R/compare.py examples $WORK/out A_default \
  --report docs/external_refs/2026-12-12-replay-sensitivity \
  --example A_cv2v5:geometric_stack:beagle_203.jpg \
  --example C_nehalem:single_RandomSunFlare:scottish_terrier_166.jpg \
  --example A_noopt:noise_stack:beagle_203.jpg \
  --example D_arm64:single_HEStain:Bengal_48.jpg
```

Emulated pass-1 runs take 30–140 minutes each on 4 vCPUs; native runs take
about 10 minutes. Run them in parallel.

Diagnostics:

```bash
python $R/matmul_check.py                  # exit 1 if the BLAS float32 fault is present
python $R/stack_prefix.py IMAGE --out A    # on each machine, then:
python $R/stack_prefix.py --compare A B
```
