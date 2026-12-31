# Session: dvc-usage-and-variant-seed

Date: 2026-12-31

## Commands Run

- `/capture` → wrote this summary

## Decisions

- No Dataset `.dvc` file is in Git, now or ever. `.dvc/config` is empty, and `dvc_vm_environ` makes no-SCM repositories. The agent first claimed that Git holds the DVC Registry. It took that from doc prose without checking the repo.
- The docs keep no Git instruction for `.dvc` files, for or against. Remove wrong content; do not add reversals, which clutter the instructions.
- Correcting a Dataset for model input requirements is started by the training workflow, through preflight. This entrypoint differs from acquisition and augmentation. The branch's use of DVC here is intended.
- Use "model input requirements", not "model fit". "Fit" clashes with domain terms.
- The preflight correction reads its seed from `cfg.train.seed`. A CLI seed broke the rule in `project_instructions.md` ("Random seeds"). `make_variant.py` keeps its `--seed` flag; the agent's change there was reverted.
- Whether a training-workflow correction counts as a Dataset Variant is still open.
- The "Correct a Dataset to fit its model" section belongs in the training docs, not `data.md`. Rename `data.md`, and possibly split it. Track this in #152 with broad items and little editorializing.
- Drop the "fit" wording item and the removed-flags item from #152. The agent may have invented their reason.
- Create `GLOSSARY.md` with only the 10 terms of highest combined importance, rarity, and difference from common usage.
- Push the changes to PR #151 with a note that it needs review.

## Files Changed

On `dev/inspiring-goodall-jzgppr` (PR #151):

- `52c5fb3` docs:
  - `docs/agents/data.md`, `docs/guide/dataset.rst`, and `feral-vision/scripts/data/make_variant.py` (docstring): removed the Git lines about `.dvc` files.
  - `GLOSSARY.md`: new; ten terms that matter most and differ most from common usage.
- `2c542ef` fix(preflight):
  - `feral-vision/terraform/preflight/preflight.py` and `src/templates/terraform/preflight/preflight.py`: removed `--variant-seed` and the `VariantCorrection.seed` field; the correction now passes `cfg.train.seed`.
  - `tests/test_training_deployment.py`: sets `train.seed` and checks that the seed is passed through.
- PR #151 has a comment saying it needs review before merge.

## Open Issues

- #152 lists the doc work: move the correction section to the training docs, rename or split `data.md`, decide the Dataset Variant question, and fix the links.
- `docs/agents/data.md:325` names `--seed`. That fits `make_variant.py` but not preflight.
- `register.sh` runs `dvc add` in the root checkout. Nothing keeps the `.dvc` file it creates. `dvc_vm_environ` keeps records in a catalogue on the remote. Which one is the real path is undecided.
- The agent wrongly flagged several items in its first review of the branch, then took them back. Problems 2–4 were not problems: no `conf/augmentation/` config is needed, the published Artifact is the right source, and preflight is the intended entrypoint.
- `log_variant_to_mlflow` was raised as outside MLflow's ownership. The user did not decide it.

## Next Steps

1. Review PR #151, including `52c5fb3` and `2c542ef`.
2. Work #152: move the correction section into the training docs, then rename or split `data.md`.
3. Decide whether a training-workflow correction is a Dataset Variant, and record it in #152.
4. Decide where a registered `.dvc` record is kept: the `dvc_vm_environ` catalogue or `register.sh` output.
