# Glossary

These ten terms matter most and differ most from common usage.
The full list is in [the domain glossary](docs/domain/glossary.md).

| Term | Meaning in Feral Vision | Do not confuse with |
| --- | --- | --- |
| Dataset Artifact | The published prefix `data/<data config>/<version>/`. It holds `payload/` and `dataset-artifact.json`. GPU training reads and hashes that manifest. | An MLflow artifact; a Model Artifact; a Dataset |
| Dataset Variant | A Dataset made by subsetting, combining, or augmenting another. It is itself a Dataset. | Configuration Variant |
| Model input requirements | The image facts in `model.details`: `input_size` with `fixed_input_size`, `min_input_size`, `size_divisor`, and `in_channels`. Only the model config sets them. An unset fact is no requirement. | `data.fit`; `Trainer.fit`; model fit in statistics |
| Publish | Upload `payload/` and `dataset-artifact.json` to a new, reviewed prefix. Each object gets a retention lock. | `dvc push`; acquisition |
| DVC Registry | The intended DVC store of versioned Datasets. Its remote is the dataset bucket's `/dvc` prefix. That storage alone does not make it a registry. | A DVC remote; general storage |
| Engine workflow | Runs the model. Training, evaluation, and inference differ only in model mode. It links to the Data workflow only through versioned artifacts. | A linear pipeline; the Data workflow |
| Run Recipe | One complete YAML file in `feral-vision/conf/runs/`. It names the model and Dataset. A workflow script reads it; the file runs nothing. | Configuration Variant; a workflow |
| Configuration Variant | One named config file for one configuration concern. | Run Recipe; Dataset Variant; a config group |
| Run Record | The durable evidence of one training run: resolved parameters, metrics, metadata, artifacts, and lineage. | Run Recipe; a log file |
| Model Version | One architecture revision with one weight set, under a Registered Model. A new shape or new weights make a new version. | Checkpoint; Registered Model |
