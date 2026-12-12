# ML data versioning and experiment tracking: tool evaluation

> Superseded by [2026-12-12-mlops-stack-adversarial-eval.md](2026-12-12-mlops-stack-adversarial-eval.md). This file did not read the repository; see its Section 9.

Evidence file. Research date: December 2026. Versions come from PyPI JSON (read via curl). GitHub API access was blocked in this session, so commit activity was not checked. Release dates stand in for activity.

## 1. Verdict

- Best pair: **DVC + MLflow**. It is still the best open-source, self-hostable pair for this project.
- Caveat: DVC releases have slowed (latest 3.67.1, 31 Mar). Its stewardship moved to lakeFS. Pin versions. Keep lakeFS + MLflow as the fallback.
- Best single tool: **ClearML**. It beats the pair on built-in lineage and one UI. It loses on server license (SSPL) and on lock-in.
- No pair needs a second data tool. FiftyOne is an optional viewer, not a system of record.

## 2. Candidates (latest release from PyPI, read December 2026)

| Tool                               | Latest           | Released                | Status                                                         | Role                           |
| ---------------------------------- | ---------------- | ----------------------- | -------------------------------------------------------------- | ------------------------------ |
| DVC (`dvc`)                        | 3.67.1           | 2026-03-31              | Active but slow cadence. Open source, now stewarded by lakeFS. | Data + pipeline + exp          |
| DVCLive (`dvclive`)                | 3.49.1           | 2026-06-05              | Maintained                                                     | Metric logger for DVC          |
| DVC remotes (`dvc-s3` / `dvc-gs`)  | 3.3.0 / 3.1.0    | 2026-01-16 / 2026-06-09 | Maintained                                                     | Bucket backends                |
| MLflow (`mlflow`, `mlflow-skinny`) | 3.18.1           | 2026-12-09              | Very active. Apache-2.0.                                       | Tracking, UI, registry         |
| Hydra (`hydra-core`)               | 1.3.8            | 2026-10-25              | Maintained. MIT.                                               | Config composition             |
| ClearML (`clearml`)                | 2.4.1            | 2026-12-10              | Very active. SDK Apache-2.0. Server SSPL.                      | Tracker + data + orchestration |
| W&B (`wandb`)                      | 0.31.3           | 2026-12-03              | Active. Docs now sit on a CoreWeave domain. Closed SaaS.       | Tracker + artifacts            |
| lakeFS (`lakefs` client)           | 0.17.0           | 2026-11-19              | Active                                                         | Git-like data lake versioning  |
| Oxen (`oxen`)                      | 2.0.1            | 2026-09-16              | Active                                                         | Data versioning                |
| DagsHub client (`dagshub`)         | 0.7.3            | 2026-10-14              | Active. Hosted platform.                                       | Bundles DVC + MLflow           |
| FiftyOne (`fiftyone`)              | 1.22.1           | 2026-09-29              | Active. Apache.                                                | Dataset viewer/curation        |
| Label Studio (`label-studio`)      | 1.23.2           | 2026-09-29              | Active                                                         | Annotation                     |
| Comet (`comet-ml`)                 | 3.59.0           | 2026-11-17              | Active. Closed SaaS.                                           | Tracker                        |
| LanceDB (`lancedb`) / `pylance`    | 0.42.1 / 15.0.0  | 2026-11-30              | Active                                                         | Columnar format with versions  |
| Delta Lake (`deltalake`)           | 1.7.0            | 2026-11-23              | Active                                                         | Table format                   |
| Quilt (`quilt3`)                   | 8.1.0            | 2026-11-14              | Active                                                         | Package versioning             |
| Kedro                              | 1.9.0            | 2026-12-07              | Active                                                         | Pipeline framework             |
| ZenML                              | 0.99.0           | 2026-11-19              | Active                                                         | Orchestrator + tracker         |
| Metaflow                           | 2.19.41          | 2026-11-06              | Active                                                         | Workflow                       |
| Flyte (`flyte` / `flytekit`)       | 2.17.0 / 1.16.32 | 2026-12-10 / 2026-11-03 | Active                                                         | K8s orchestrator               |
| Kubeflow Pipelines (`kfp`)         | 2.18.3           | 2026-12-02              | Active                                                         | K8s orchestrator               |

## 3. Excluded tools and reasons

| Tool                                    | Reason                                                                                                                                                 |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Neptune                                 | Hosted service wound down after acquisition by OpenAI. PyPI shows `neptune-scale` 0.30.0 (2025-11-26) and `neptune` 1.14.0.post2 (2026-03-17). Sunset. |
| Guild AI                                | `guildai` 0.9.0, last release 2023-02-25. Abandoned.                                                                                                   |
| Aim                                     | `aim` 3.29.1, last release 2025-05-08. No release for over a year.                                                                                     |
| Sacred                                  | `sacred` 0.8.7, last release 2024-11-26. Stale.                                                                                                        |
| Pachyderm                               | `pachyderm-sdk` 2.12.2, last release 2025-01-15. Kubernetes-only. Too heavy for a small local team. (Weight is INFERENCE.)                             |
| Dolt                                    | Row/table versioning. Poor fit for image files. Version not checked. UNVERIFIED.                                                                       |
| XetHub                                  | Not checked. UNVERIFIED. Not recommended without a primary source.                                                                                     |
| Git LFS, TensorBoard                    | Not evaluated in depth. Git LFS has no lineage or run link. TensorBoard has no data versioning. (INFERENCE.)                                           |
| Kedro, ZenML, Metaflow, Flyte, Kubeflow | Orchestrators. They add a framework and do not replace a data versioner plus tracker. Overkill for one GPU box. (INFERENCE.)                           |
| DVCLive as the tracker                  | It is a logger for DVC. Its UI is DVC Studio or an editor extension. Not a self-hosted browsable UI. See Section 8.                                    |

## 4. Pair comparison

Scores: 1 (poor) to 5 (strong). Scores are INFERENCE from the evidence in Section 9. Weights are equal.

| Criterion                             | DVC + MLflow                                                          | lakeFS + MLflow                            | ClearML (single)                   | DagsHub (DVC+MLflow hosted) | W&B (single)    |
| ------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------ | ---------------------------------- | --------------------------- | --------------- |
| Native link: run records data version | 2 (manual tag)                                                        | 4 (documented commit tag + dataset source) | 5 (task links dataset ID)          | 4                           | 4               |
| Hydra config capture                  | 4 (DVC composes `params.yaml`; log it to MLflow)                      | 3 (manual)                                 | 5 (OmegaConf logged automatically) | 4                           | 4               |
| Double storage of artifacts           | 4 (data in DVC remote; checkpoints and sample images in MLflow store) | 4                                          | 4                                  | 4                           | 3               |
| Role overlap and conflict             | 3 (`dvc exp` vs MLflow runs overlap; fix by rule)                     | 5                                          | 5                                  | 3                           | 5               |
| Compare architecture/augment variants | 4 (MLflow UI)                                                         | 4                                          | 4                                  | 4                           | 5               |
| Lineage dataset -> augment -> model   | 3 (`dvc.yaml` DAG + tags)                                             | 3                                          | 4                                  | 3                           | 4               |
| One-command reproduce                 | 5 (`dvc repro`)                                                       | 2                                          | 3                                  | 5                           | 2               |
| Self-hosting burden                   | 5 (SQLite/file store; remote is your bucket)                          | 2 (lakeFS server + DB)                     | 2 (Mongo, Elastic, Redis)          | 1 (hosted)                  | 1               |
| License and cost                      | 5 (Apache for both)                                                   | 4                                          | 3 (SSPL server)                    | 3 (free tier; paid teams)   | 2 (closed SaaS) |
| Maintenance risk                      | 3 (DVC slow)                                                          | 4                                          | 4                                  | 3                           | 3               |
| **Total (max 50)**                    | **38**                                                                | **35**                                     | **39**                             | **34**                      | **33**          |

Reading the totals:

- ClearML scores 1 above DVC + MLflow. That is within noise.
- DVC + MLflow wins on license, self-hosting, git-native reproducibility and a free tool stack.
- ClearML wins on built-in linking. It has a heavier server and an SSPL license.
- Decision rule (INFERENCE): the user wants preferably open source, a git repo as the source of truth, and a small team on one GPU box. That favors DVC + MLflow.

## 5. Recommended pair: DVC + MLflow

Why, focused on integration:

- The two tools do not overlap if each owns one thing. DVC owns data, pipeline and reproduction. MLflow owns run history and the UI.
- Git is the join key. Every MLflow run records the git commit automatically. The commit holds `dvc.lock`, which holds the data hashes. So commit -> data is exact.
- DVC composes Hydra configs natively. No glue code beyond one config flag.
- Both are Apache-2.0 and run with no server beyond one MLflow process.

Weak points (honest):

- The pair has no official integration page. MLflow's dataset page does not mention DVC. The data hash must be tagged by your code.
- DVC release cadence has slowed. Pin it.

## 6. Integration mechanics

### Ownership

| Responsibility                                   | Owner                                              |
| ------------------------------------------------ | -------------------------------------------------- |
| Raw dataset versions                             | DVC (`data/raw.dvc`, remote in the cloud bucket)   |
| Augmented/derived dataset versions               | DVC pipeline stage output (`dvc.yaml`, `dvc.lock`) |
| Config composition (model, augment, data groups) | Hydra, run through DVC                             |
| Pipeline DAG and one-command reproduce           | DVC (`dvc repro`)                                  |
| Run history, metrics, checkpoints, sample images | MLflow                                             |
| Code version                                     | Git (MLflow records it)                            |
| Run -> data link                                 | Your `train.py`: tags from `dvc.lock`              |

Rule: do not use `dvc exp` as the comparison UI. Use MLflow for comparison. Use `dvc exp run -S` only to launch and queue variants.

### How a run records the data version

1. `dvc.lock` stores a content hash per stage output (`hash` key in DVC 3.x).
2. `train.py` reads `dvc.lock`. It logs these MLflow tags: `dvc.raw.hash`, `dvc.augmented.hash`, `git.dirty`.
3. It logs `dvc.lock` and the composed `params.yaml` as artifacts.
4. It builds a manifest DataFrame (file path, label, bbox) and calls `mlflow.data.from_pandas(df, source=..., name=...)`, then `mlflow.log_input(ds, context="training")`. The run page then shows the dataset and its digest. (INFERENCE: `from_pandas` fits a manifest. Test it.)
5. MLflow sets `mlflow.source.git.commit` itself.

### How Hydra configs flow in

1. Enable once: `dvc config hydra.enabled True`.
2. Put groups under `conf/` with a `config.yaml` defaults list.
3. Run: `dvc exp run -S model=unet_resnet50 -S augment=heavy`.
4. DVC writes the composed `params.yaml`. `dvc.yaml` stages declare `params:` so DVC tracks them.
5. `train.py` reads `params.yaml`. It does not use `@hydra.main()`.
6. `train.py` logs the flattened params with `mlflow.log_params` and the file as an artifact.

### Directory layout

```
conf/
  config.yaml          # defaults list
  model/               # architecture variants
  augment/             # augmentation variants
  data/
data/
  raw/                 # DVC-tracked (raw.dvc)
  augmented/           # DVC stage output
src/feral_segmentor/
  augment.py
  train.py             # reads params.yaml, logs to MLflow
dvc.yaml               # stages: augment, train
dvc.lock               # committed
params.yaml            # composed; committed on accepted runs
mlruns/ or mlflow.db   # gitignored
```

### Commands

```bash
uv pip install "dvc[s3]==3.67.1" "mlflow==3.18.1" "hydra-core==1.3.8"   # use dvc[gs] for GCS
dvc config hydra.enabled True
dvc remote add -d storage s3://BUCKET/dvc            # or gs://
dvc add data/raw && git add data/raw.dvc .gitignore
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
dvc exp run -S model=unet_resnet50 -S augment=heavy  # one variant
dvc exp run --queue -S model=unet_resnet50 -S augment=light && dvc queue start
dvc push && git push
# reproduce a past run from its logged commit:
git checkout <mlflow.source.git.commit> && dvc pull && dvc repro
```

## 7. Known pitfalls

- DVC Hydra composition is not a reproducer. It recomposes `params.yaml` each run. Reproduce with `dvc repro` on a committed `params.yaml`.
- DVC does not pass the Hydra config to `@hydra.main()`. Remove that decorator in DVC-driven stages.
- `dvc exp` runs live in git refs, not in your branch. Apply or branch a result before relying on its `dvc.lock`.
- Hash key name differs by DVC version (`hash` in 3.x, `md5` in older). Read both.
- MLflow dataset digests come from the logged object (the manifest), not image pixels. Always tag the DVC hash too.
- Checkpoints in MLflow and data in DVC use two stores. Keep checkpoints out of DVC to avoid double storage. Log only the best checkpoint.
- Log sample augmented images as a small fixed grid per run. Do not log the whole augmented set to MLflow.
- Tag a run `git.dirty=true` if the tree is dirty. A dirty run is not reproducible.
- Pin DVC. Releases are infrequent and stewardship changed. Re-check the project before upgrading.
- MLflow has no native Hydra support (not found in the docs read). Flatten params yourself.
- `dvc` and `mlflow` both pull heavy dependencies. Use `mlflow-skinny` in worker environments if size matters.

## 8. Single tool vs pair

- ClearML: auto-captures OmegaConf, links tasks to datasets, shows a UI. Costs: Mongo + Elastic server, SSPL server license, and its own dataset store.
- W&B: strong UI and artifacts. Closed SaaS, now under CoreWeave. Not self-hostable for free.
- DagsHub: bundles DVC + MLflow in a hosted service. Good if you want no server. Not self-hosted.
- Oxen: git-like data versioning. Tracking features are thin next to MLflow. Needs a second tool for run UI.
- DVCLive + DVC Studio: no extra server for logging, but the UI is Studio or an editor extension, not a self-hosted browsable UI. (INFERENCE.)

A single tool beats the pair only if you accept ClearML's server stack and license. For this project, the pair is lighter and more git-native.

## 9. Evidence table

| #   | Claim                                                      | Version / date                | Tag                             | Verbatim quote                                                                                                                             | URL read                                                                                                                                  |
| --- | ---------------------------------------------------------- | ----------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | DVC latest release on PyPI                                 | 3.67.1, 2026-03-31            | OFFICIAL                        | PyPI JSON `info.version` = `3.67.1` (data, not prose)                                                                                      | https://pypi.org/pypi/dvc/json                                                                                                            |
| 2   | DVC repo lists recent releases; hosted under treeverse     | releases page, no years shown | OFFICIAL                        | "3.67.1: 31 Mar" (summary of page, not verbatim)                                                                                           | https://github.com/treeverse/dvc/releases                                                                                                 |
| 3   | lakeFS acquired DVC; DVC stays open source                 | 2026                          | OFFICIAL                        | "DVC, an early pioneer of the data version control category, will continue as an independent open source tool."                            | https://lakefs.io/media-mentions/lakefs-acquires-dvc-uniting-data-version-control-pioneers/                                               |
| 4   | lakeFS takes stewardship                                   | same                          | OFFICIAL                        | "will take on stewardship of the DVC open source project"                                                                                  | same                                                                                                                                      |
| 5   | MLflow latest on PyPI                                      | 3.18.1, 2026-12-09            | OFFICIAL                        | PyPI JSON `info.version` = `3.18.1`                                                                                                        | https://pypi.org/pypi/mlflow/json                                                                                                         |
| 6   | MLflow dataset tracking via `log_input`                    | MLflow docs latest            | OFFICIAL                        | "mlflow.log_input(dataset, context=\"training\")" (page shows this call)                                                                   | https://mlflow.org/docs/latest/ml/dataset/                                                                                                |
| 7   | Dataset digest computed automatically                      | same                          | OFFICIAL                        | "Unique hash/fingerprint for dataset identification (automatically computed)"                                                              | same                                                                                                                                      |
| 8   | MLflow dataset page does not mention DVC or lakeFS         | same                          | OFFICIAL (NOT FOUND)            | Fetch summary: "Neither tool is mentioned anywhere in the page." (summary, not verbatim)                                                   | same                                                                                                                                      |
| 9   | MLflow auto-sets git commit tag                            | latest                        | OFFICIAL                        | "MLflow automatically sets several system tags to capture execution context." Table lists `mlflow.source.git.commit` as "Git commit hash". | https://mlflow.org/docs/latest/ml/tracking/tracking-api/                                                                                  |
| 10  | MLflow backend can be SQLite/PostgreSQL/MySQL              | latest                        | OFFICIAL                        | "The MLflow client can interface with a SQLAlchemy-compatible database (e.g., SQLite, PostgreSQL, MySQL) for the backend."                 | https://mlflow.org/docs/latest/ml/tracking/                                                                                               |
| 11  | MLflow UI compares runs across experiments                 | latest                        | OFFICIAL                        | "Experiment-based run listing and comparison (including run comparison across multiple experiments)"                                       | same                                                                                                                                      |
| 12  | MLflow artifacts can go to cloud storage                   | latest                        | OFFICIAL                        | "different storage options such as Amazon S3 and Azure Blob Storage"                                                                       | same                                                                                                                                      |
| 13  | MLflow docs have no Hydra mention                          | latest                        | OFFICIAL (NOT FOUND)            | Fetch summary: "doesn't mention Hydra or OmegaConf" (summary, not verbatim). Only the autolog page was read.                               | https://mlflow.org/docs/latest/ml/tracking/autolog/                                                                                       |
| 14  | DVC Hydra support must be enabled                          | DVC docs                      | OFFICIAL                        | "You must explicitly enable this feature with:" then `dvc config hydra.enabled True`                                                       | https://doc.dvc.org/user-guide/experiment-management/hydra-composition                                                                    |
| 15  | DVC composes one params.yaml                               | same                          | OFFICIAL                        | "Hydra will be used to compose a single `params.yaml` before executing the experiment."                                                    | same                                                                                                                                      |
| 16  | Config groups live in `conf`                               | same                          | OFFICIAL                        | "By default, DVC will look for Hydra config groups in a `conf` directory"                                                                  | same                                                                                                                                      |
| 17  | Override with `--set-param`                                | same                          | OFFICIAL                        | "We can now use dvc exp run --set-param to modify the config composition on-the-fly"                                                       | same                                                                                                                                      |
| 18  | Composition is not for reproduction                        | same                          | OFFICIAL                        | "so it is not a reliable way to reproduce past experiments"                                                                                | same                                                                                                                                      |
| 19  | Remove `@hydra.main()`                                     | same                          | OFFICIAL                        | "DVC will not pass the Hydra config to `@hydra.main()`"                                                                                    | same                                                                                                                                      |
| 20  | `--set-param` updates params file; sweeps need `--queue`   | DVC docs                      | OFFICIAL                        | "This will update the parameters file (`params.yaml` by default) before running the experiment."                                           | https://doc.dvc.org/command-reference/exp/run                                                                                             |
| 21  | Experiments avoid git pollution                            | same                          | OFFICIAL                        | "without polluting it with unnecessary Git commits, branches, directories, etc."                                                           | same                                                                                                                                      |
| 22  | Only tracked files are saved to an experiment              | same                          | OFFICIAL                        | "Only files tracked by either Git or DVC are saved to the experiment."                                                                     | same                                                                                                                                      |
| 23  | Experiments are git refs                                   | DVC docs                      | OFFICIAL                        | "Experiments are custom Git references (found in .git/refs/exps) with one or more commits based on HEAD."                                  | https://doc.dvc.org/user-guide/experiment-management                                                                                      |
| 24  | DVCLive role                                               | same                          | OFFICIAL                        | "One way to generate these parameters, metrics, and plots (and to automatically configure them) is with DVCLive."                          | same                                                                                                                                      |
| 25  | Hydra writes `.hydra/` dumps                               | Hydra 1.3 docs                | OFFICIAL                        | "`overrides.yaml`: The command line overrides used"                                                                                        | https://hydra.cc/docs/tutorials/basic/running_your_app/working_directory/                                                                 |
| 26  | Hydra no chdir by default                                  | same                          | OFFICIAL                        | "As of Hydra v1.2, `hydra.job.chdir` defaults to `False`."                                                                                 | same                                                                                                                                      |
| 27  | lakeFS + MLflow documented: commit tag and dataset source  | lakeFS docs                   | OFFICIAL                        | `mlflow.set_tag("lakefs_commit", head_commit_id)` (code, from fetch summary)                                                               | https://docs.lakefs.io/integrations/mlflow/                                                                                               |
| 28  | ClearML captures Hydra OmegaConf                           | ClearML docs                  | OFFICIAL                        | "automatically logs the `OmegaConf` which holds all the configuration files, as well as values overridden during runtime."                 | https://clear.ml/docs/latest/docs/integrations/hydra/                                                                                     |
| 29  | ClearML dataset parents and merge                          | ClearML docs                  | SECONDARY (search snippet only) | "it will automatically pull all parent datasets and merge them into one output folder"                                                     | https://clear.ml/docs/latest/docs/clearml_data/clearml_data_sdk/ (search result, not read in full)                                        |
| 30  | ClearML server is SSPL; SDK/UI Apache-2.0                  | ClearML terms                 | WEB SEARCH                      | "Apache-2.0 for SDK/UI; SSPL v1.0 for Server; see repository LICENSE files" (search snippet)                                               | https://clear.ml/legal/open-source/terms (snippet only)                                                                                   |
| 31  | Neptune hosted service wound down                          | Neptune docs                  | OFFICIAL                        | "We will wind down the hosted (SaaS) service after a 3‑month transition period"                                                            | https://docs.neptune.ai/transition_hub                                                                                                    |
| 32  | Oxen: git-like data versioning                             | Oxen docs                     | OFFICIAL                        | "git-like version control for data that can scale to terabytes"                                                                            | https://docs.oxen.ai/                                                                                                                     |
| 33  | W&B docs moved to CoreWeave domain                         | W&B docs                      | OFFICIAL                        | Redirect 301 from docs.wandb.ai to docs.coreweave.com                                                                                      | https://docs.wandb.ai/models/artifacts/                                                                                                   |
| 34  | Common practice: tag DVC hash in MLflow; no official guide | blogs                         | SECONDARY / WEB SEARCH          | "DVC 3.0+ uses `hash`, while older versions used `md5`" (search summary of course page)                                                    | https://apxml.com/courses/data-versioning-experiment-tracking/chapter-4-integrating-dvc-mlflow/logging-dvc-metadata-mlflow (snippet only) |
| 35  | DagsHub: no shutdown found; free Individual tier           | search                        | WEB SEARCH                      | Plans page snippet shows Individual at $0 per user per month.                                                                              | https://dagshub.com/plans (snippet only)                                                                                                  |
| 36  | Guild AI, Aim, Sacred, Pachyderm SDK stale                 | PyPI                          | OFFICIAL                        | PyPI JSON dates: 2023-02-25, 2025-05-08, 2024-11-26, 2025-01-15                                                                            | https://pypi.org/pypi/guildai/json and siblings                                                                                           |

## 10. Conflicts

- Neptune shutdown date differs across sources (a search summary gave three dates). Neptune's own page was used. No date is stated here.
- ClearML server license: aggregators list Apache-2.0. ClearML's terms say SSPL for the server. The terms were used.
- DVC cadence vs. project health: PyPI shows a release gap since 3.67.1. The lakeFS page says DVC continues as open source. Both can be true.

## 11. Open questions

- DVC commit activity after the stewardship change. GitHub API was blocked. Test: read the commit graph on the repo page.
- Whether `mlflow.data.from_pandas` with a manifest of image paths gives a stable digest. Test: log the same manifest twice. Compare digests.
- Whether DVC Hydra composition handles nested group overrides used here. Test: `dvc exp run -S model=X -S augment=Y -vv` and inspect `params.yaml`.
- DVCLive + MLflow: the DVCLive MLflow page returned 404. Not settled. Not needed for this design.
- Git LFS, TensorBoard, Dolt, XetHub were not read. Treat their status as UNVERIFIED.
- Oxen server license and self-hosting terms were not read.

## 12. Inferences

- INFERENCE (from 6, 8, 9, 14-17): The join key is git. The pair needs about 40 lines of glue in `train.py`.
- INFERENCE (from 18, 23): Use `dvc exp run -S` to launch, MLflow to compare, and `dvc repro` to reproduce.
- INFERENCE (from 3, 4, 36, 1): DVC stays usable but carries more maintenance risk than MLflow. Pin it. Fallback is lakeFS + MLflow (claim 27).
- INFERENCE (from 28-30): ClearML is the best single tool. It costs server complexity and SSPL.
- INFERENCE (from 31, 33, 36): Neptune, Guild AI, Aim and Sacred are out. W&B is closed SaaS.
