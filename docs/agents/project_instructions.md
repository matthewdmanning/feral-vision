# Project Instructions

**Use only the provider's docs for facts about a model. Never run a model to find
or verify a fact.** When the docs do not state it, leave it out and tell the user.

This is the canonical shared guidance for agents working in Feral Vision.
Platform entrypoints link here instead of maintaining copies.

## Correctness and error handling

Write good code. Test it effectively and efficiently instead of catching errors
that won't reasonably occur given the codebase.

An exception to this rule requires identifying a concrete case where the catch
is demonstrably useful and establishing that catching the error is the best
way to handle that case. Keeping execution running is not sufficient by itself.

## Random seeds

Set a seed for every random choice, and record it with the result. This covers
training, data preparation, evaluation, scripts, and tests.

- **Set** the seed as an integer in the Hydra config. A schema default counts.
  In a test, a literal seed in the code is both set and recorded.
- **Pass** it to every generator that the step uses: Python, NumPy, PyTorch, and
  any generator that a library keeps for itself. Albumentations ignores the
  global seeds, so seed its pipeline directly.
- **Record** the seed that was used: in the run's resolved config in MLflow, in
  the Hydra config of a [Dataset change](data.md#recorded-changes), or in a file
  beside any other output. Record `null` for a step that makes no random choice.

## File Format

Dated project documents use `YYYY-MM-DD-{activity_name}`. The `activity_name`
is the name of the sprint, if one is active. If the activity name is not known,
ask the user.

Code files and agent instruction files, including files under `docs/agents/`,
do not use this naming convention.

## Code location

[Module layout](../domain/modules.md) is authoritative for the released library,
templates, production implementation, and development tools. The released
`src/sightkit_learn/` package contains reusable behavior; concrete recipes,
cloud resources, and acquisition scripts live in `feral-vision/`.

The library includes the training loop and reusable training orchestration.
Executable control flow is not evidence that code is production-specific.
Before reviewing training code or classifying it for release, read
[Training architecture](training.md).

The generic library must not import production scripts, configuration files,
or other project code outside its library package.

## Routing

All agents must read the [glossary](../domain/glossary.md) for project-specific vocabulary.

Every task belongs to one production workflow. Before any other reference,
read [Production workflows](../domain/modules.md#production-workflows): it says
which workflow the task is in, where that workflow runs, and its starting
document.

Read only the sections and linked documents required for the task you were
instructed to perform. Follow an explicitly required reference before acting;
otherwise, do not load unrelated guidance merely because it is listed here.

## Dated documents

When a folder contains documents named `YYYY-MM-DD-{activity_name}`, read only
the document with the most recent date. Naming determines recency; all earlier
dated documents in that folder are stale unless the user explicitly asks for
one.

## Tool ownership

- **DVC** owns raw, processed, and augmented Datasets and Dataset Artifacts. It
  does not own training or evaluation runs, checkpoints, or metrics.
- **Hydra** owns tunable configuration in `conf/`; complete named Run Recipes
  own executable selection.
- **MLflow** owns run metrics, artifacts, checkpoints, metadata, and links from
  model versions to Dataset Artifacts. Raw data directories must not be logged
  to MLflow.
- **MLflow Model Registry** owns Registered Models; its offline journal is only
  a retry buffer.
- **Albumentations** is the only augmentation library. Do not augment images
  or annotations with another library, such as TorchVision transforms,
  Kornia, or imgaug.
- **Scripts and source code** own workflow control.

## Cloud change discipline

### Provision with Terraform

Terraform provisions every new cloud resource: buckets, VMs, service
accounts, Artifact Registry repositories, secrets, functions, log sinks, and
the like. No agent, script, or Python client creates one. Route a new
resource to [`terraform-engineer`](../../.claude/agents/terraform-engineer.md).
Objects in a bucket and images in a registry are data, not resources; the
Python clients and scripts move them.

### Mandatory Google Cloud skills

Before planning, reviewing, implementing, or executing Google Cloud operations,
read and apply the skills below for the applicable scope. This includes
read-only checks, Terraform, client libraries, REST APIs, and shell scripts;
skills are not optional CLI helpers.

| Scope | Required skill |
| --- | --- |
| All Google Cloud operations: establish the caller, execution environment, target, authentication, and authorization | [google-cloud-recipe-auth](../../.agents/skills/google-cloud-recipe-auth/SKILL.md) |
| Cloud Storage bucket/object operations and configuration, including reads, transfers, access, lifecycle, and retention | `google-cloud-storage:google-cloud-storage-basics` |
| Designing or creating a new Cloud Storage bucket in Terraform | [google-cloud-storage-bucket-architect](../../.agents/skills/google-cloud-storage-bucket-architect/SKILL.md) |

Resolve the Cloud Storage plugin skill by name from the session's available
skills; do not hard-code a machine-specific plugin installation path. Bucket
creation requires both the storage basics and bucket architect skills. Use
storage basics for existing buckets; do not invoke bucket architect outside
its creation scope.

State which skills are being applied. If a required skill cannot be found or
read, report the missing skill and stop the affected work rather than silently
substituting remembered guidance. Follow the skill's relevant references and
apply its requirements to the actual operation, not merely mention its name.

Before any cloud resource attempt, use the applicable repository documentation,
existing configurations, workspace context, and available non-cloud tools to
establish the intended behavior and prerequisites.

### Live cloud access

| Agent | Live access |
| --- | --- |
| [`google-cloud-engineer`](../../.claude/agents/google-cloud-engineer.md) | Python API clients and MCP tools for Google Cloud services. Writes follow the confirmation rules of Google's skills. |
| [`terraform-engineer`](../../.claude/agents/terraform-engineer.md) | [`check_training_image.py`](../../feral-vision/scripts/cloud/check_training_image.py), before a new Docker image upload. See [Check for an existing image first](cloudops.md#check-for-an-existing-image-first). |

Other agents route live cloud work to `google-cloud-engineer`.

## Agent references

| If your task involves… | Reference | File contents |
| --- | --- | --- |
| choosing a workflow, or a new data source, dataset, training run, evaluation, or inference task | [Production workflows](../domain/modules.md#production-workflows) | Data versus Engine workflow, where each runs, and each workflow's starting document. |
| project architecture or system integration | [Program flow](program-flow.md) | Data, model-sourcing, and cloud-training flows. Tool ownership: **DVC**. |
| training code, training contracts, or deciding whether training code belongs in the release | [Training architecture](training.md) | Library training behavior versus concrete Hydra/Terraform choices; brownfield review constraints. |
| inference, MLflow model reloading, or prediction input/output contracts | [Inference](inference.md) | Native MLflow loading, Hydra configuration, prepared inputs, and preserved model outputs. |
| tensor dtypes, mixed precision, quantization, or device precision support | [Data types and execution precision](../guide/precision.rst) | Hardware/runtime choices, target dtype preservation, and current AMP limitations. |
| project code or authored documentation | [Coding standards](coding-standards.md) | Documentation and code-quality requirements. |
| user-facing chat, summaries, or an operator command | [User interactions](user-interactions.md) | User-facing collaboration preferences, CLI ownership, and copy-pasteable command requirements. Tool ownership: **Scripts and source code**. |
| Python tests, fixtures, or model examples | [Test writing and review](testing.md) | Pytest best practices, mocking scope, and test-data rules. |
| a published Dataset that does not fit the recipe's model, or a new Dataset Variant | [Correct a Dataset to fit its model](data.md#correct-a-dataset-to-fit-its-model) | Derive a correction from `model.details`, register the Variant with DVC, publish it. Tool ownership: **DVC**. |
| a Cloud Storage path: where a raw source, Dataset version, model checkpoint, or run output goes | [Bucket layout](bucket-layout.md) | One folder rule named after Hydra config groups and files; earlier paths. |
| data ingestion, dataset layout, or publication | [Data and ingestion](data.md) | Dataset layout, publication, lineage, and acquisition. Tool ownership: **DVC**. |
| choosing an Ultralytics YOLO family or model config | [Ultralytics YOLO model families](../external_refs/ultralytics_yolo_models.md) | Tasks, benchmarks, strengths and weaknesses of YOLOv8, YOLO11 and YOLO26, and the YOLOv8 architecture variants, from the official docs. |
| image formats, channels, bit depth, value range, input size, or EXIF orientation that a model or reader accepts, including IR trail camera images | [Image input requirements](../external_refs/image_input_requirements.md) | Rules for each reader (TorchVision, OpenCV, Ultralytics, Pillow, Transformers) and model family (YOLO, TorchVision, Transformers, DINOv2, timm), with pinned sources. |
| Hydra or model configuration | [Configuration](configuration.md) | Recipe and reproducibility requirements. Tool ownership: **Hydra**. |
| locating a Hydra configuration concern | [Hydra configuration index](hydra.md) | Configuration README index by concern. Tool ownership: **Hydra**. |
| a new cloud resource, or Terraform modules, state, plans, or Cloud Resource lifecycle | [`terraform-engineer` agent](../../.claude/agents/terraform-engineer.md) | Author HCL, debug failed runs, plan destroys. Tool ownership: **Terraform**. |
| live Google Cloud checks or changes: Artifact Registry, Compute Engine, Cloud Storage, IAM, Cloud Logging | [`google-cloud-engineer` agent](../../.claude/agents/google-cloud-engineer.md) | Run reads; run writes under Google's skill confirmation rules. |
| cloud identity, image builds, VMs, or cloud training | [Cloud Operations](cloudops.md) | Cloud-service credentials and operational entrypoints. Tool ownership: **Scripts and source code**. |
| **a claim that the training image is or is not built, or a decision to build it** | [Check for an existing image first](cloudops.md#check-for-an-existing-image-first) | **Run `uv run --frozen python feral-vision/scripts/cloud/check_training_image.py` first.** |
| a missing tool, a failing MCP server, a plugin, a Claude or Git hook, or the cloud session setup | [Environment setup](environment-setup.md) | Cloud environment, setup script, MCP and plugin settings, hooks, and check commands. |
| Git, GitHub Issues, pull requests, or publishing | [GitHub workflow](github.md) | Session checks, authentication, issue tracking, and branch/PR hygiene. |
| domain terminology or an architectural decision | [Domain Docs](domain.md) | Glossary and ADR discovery. |
| an agent reached for the wrong tool or source despite these routing instructions | [Pointer failures](pointer_failures.md) | Log of wrong-tool and wrong-source selections, with the agent's stated reason. |
| downloading or working directly with models that might come from Hugging Face | [`model-inspector` MCP server](../../.mcp.json) | The MCP 2 stdio server is not available until a client launches `mcp/server/main.py` (`uv run --frozen python mcp/server/main.py`). Connect to it before you touch the model. |
| a Wayfinder map or child ticket | [Wayfinding](wayfinding.md) | Map, child-ticket, dependency, and frontier conventions. |
| GitHub issue workflow labels | [Triage Labels](triage-labels.md) | Canonical labels and their meanings. |
