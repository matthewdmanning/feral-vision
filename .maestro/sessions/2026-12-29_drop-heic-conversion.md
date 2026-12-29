# Session: drop-heic-conversion

Date: 2026-12-29

Continues `2026-12-29_convert-image-formats.md`, and replaces its HEIC and `pillow-heif` parts.

## Commands Run

- `/capture` → wrote the earlier summary, then this one

## Decisions

- Merged #146 with a merge commit after a review and passing checks. This closed #142.
- The repository does not convert HEIC. Users convert it with a tool of their choice before the images join a Dataset. The user chose this to avoid the GPL code (x265) in the `pillow-heif` wheels.
- Rejected `pi-heif`: its wheels have no GPL code and it passed the converter tests, but 1.4.0 is its final release and it holds an older libheif with known security bugs.
- Preflight still blocks HEIC. The converter stops before it writes anything when a workspace holds HEIC, because the loader could not read the result.
- OpenCV, already a dependency, detects AVIF above 8 bits in place of `pillow-heif`.

## Files Changed

Merged in #146 after the earlier summary:

- `src/sightkit_learn/data/image_conversion.py` — opens images through a file object, because Pillow 13.0.0 scrambles a rotated, uncompressed gray TIFF that it opens by path
- `tests/test_image_conversion.py` — a test for that bug, and the CodeQL fix

In commit `cdca24e` on `dev/keen-keller-zbmwkr`, not in a PR:

- `src/sightkit_learn/config/requirements.py` — splits `CONVERTIBLE_IMAGE_SUFFIXES` and `HEIC_SUFFIXES`; new preflight message
- `src/sightkit_learn/data/` — `image_conversion.py`, `image_measurements.py`, and `acquisition.py` no longer read HEIC
- `pyproject.toml`, `uv.lock` — `pillow-heif` removed
- `tests/test_image_conversion.py`, `tests/fixtures/image_formats/` — HEIC images removed; a test for the messages
- `docs/`, both `conf/` trees, `.agents/skills/training-run/SKILL.md` — say that users convert HEIC

## Open Issues

- `main` still depends on `pillow-heif` until `cdca24e` merges.
- `cdca24e` passed 159 related tests and mypy. The full suite has not run on it.
- The Pillow TIFF bug has not been reported upstream. No existing report was found.
- #145: COCO JSON and CSV lists keep the old file names after a conversion.
- #144: preflight checks for models that need extra pages, extra bands, or more than 8 bits.
- The converter has run only on sample files, not on a production Dataset.

## Next Steps

1. Open a PR for `dev/keen-keller-zbmwkr` when the user asks, and merge it before the next `sightkit-learn` release.
2. Do #145 before #144: wrong file names affect the Datasets in use now.
3. Run the converter on the first production Dataset that holds BMP, TIFF, or AVIF, and check the boxes of its rotated images.
