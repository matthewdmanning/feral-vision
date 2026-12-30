"""Correct a published Dataset to fit a Run Recipe's model, and register it with DVC.

Run this on a CPU machine, never on a GPU VM. The requirements are read only
from the recipe's ``model.details``. A fitting Dataset changes nothing. Otherwise
the command makes a corrected Dataset Variant, registers it with DVC, publishes it
as a new Dataset Artifact, and records the lineage in MLflow::

    uv run --frozen python feral-vision/scripts/data/make_variant.py detection \
        gs://BUCKET/data/raw/v1 data/raw_fixed/v1 --dvc-repo .

Afterwards, commit the printed ``.dvc`` file and point the run at the new Artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from sightkit_learn.config.store import register_configs
from sightkit_learn.data.dataset_artifact import publish_dataset_artifact
from sightkit_learn.data.variant_correction import CORRECTION_KINDS
from sightkit_learn.data.variant_workflow import (
    correct_published_dataset,
    loader_reads_file_sizes,
    register_with_script,
    run_settings_for_variant,
)
from sightkit_learn.google_cloud import (
    create_service,
    execute,
    render_parameter,
    storage_client,
)

PRODUCTION_ROOT = Path(__file__).resolve().parents[2]
CONF = PRODUCTION_ROOT / "conf"
REGISTER_SCRIPT = Path(__file__).with_name("register.sh")


def write_run_settings(args: argparse.Namespace, generation: int) -> None:
    """Create a run-settings version that names the new Artifact; copy the rest."""
    import base64

    old = yaml.safe_load(
        render_parameter(args.project, args.run_parameter, args.from_run_id)
    )
    new = run_settings_for_variant(old, args.artifact_prefix, generation)
    versions = (
        create_service("parametermanager", "v1")
        .projects()
        .locations()
        .parameters()
        .versions()
    )
    parent = f"projects/{args.project}/locations/global/parameters/{args.run_parameter}"
    data = base64.b64encode(yaml.safe_dump(new).encode()).decode()
    execute(
        versions.create(
            parent=parent,
            parameterVersionId=args.new_run_id,
            body={"payload": {"data": data}},
        )
    )
    print(f"Created run settings version {args.new_run_id}")


def main(argv: list[str] | None = None) -> int:
    """Run the workflow; print the new Artifact URI, or say the Dataset already fits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", help="Run Recipe in conf/runs/, without .yaml.")
    parser.add_argument(
        "source_uri", help="Published Dataset Artifact: gs://bucket/data/name/version."
    )
    parser.add_argument(
        "artifact_prefix", help="New prefix: data/<data config>/<version>."
    )
    parser.add_argument(
        "--dvc-repo", type=Path, required=True, help="DVC repository root."
    )
    parser.add_argument(
        "--variant-root",
        type=Path,
        help="Where to write the Variant; inside the DVC repository.",
    )
    parser.add_argument(
        "--bucket", required=True, help="Dataset bucket name, without gs://."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retention-days", type=int, default=365)
    parser.add_argument(
        "--kinds", nargs="+", default=list(CORRECTION_KINDS), choices=CORRECTION_KINDS
    )
    parser.add_argument(
        "--run-parameter", help="Parameter Manager parameter of the run settings."
    )
    parser.add_argument("--project", help="Project that owns the parameter.")
    parser.add_argument("--from-run-id", help="Existing version to copy.")
    parser.add_argument(
        "--new-run-id", help="Version to create, pointing at the new Artifact."
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides.")
    args = parser.parse_args(argv)

    register_configs()
    with initialize_config_dir(version_base=None, config_dir=str(CONF)):
        cfg = compose(config_name=f"runs/{args.recipe}", overrides=args.overrides)
    details = OmegaConf.to_container(cfg.model.details, resolve=True)
    tracking = cfg.tracking
    mlflow.set_tracking_uri(tracking.tracking_uri)
    mlflow.set_experiment(tracking.experiment_name)

    source_uri = args.source_uri.rstrip("/")
    variant_root = args.variant_root or (
        args.dvc_repo / "data" / Path(args.artifact_prefix).relative_to("data")
    )
    storage = create_service("storage", "v1")

    def publish(root: Path, input_path: Path) -> str:
        return publish_dataset_artifact(
            storage_client(),
            bucket_name=args.bucket,
            artifact_prefix=args.artifact_prefix,
            payload_root=root,
            input_path=input_path,
            retention_days=args.retention_days,
        )

    def log_run(record: dict) -> None:
        with mlflow.start_run(run_name=f"variant-{args.artifact_prefix}"):
            mlflow.log_params(
                {
                    "source_artifact_uri": record["source_artifact_uri"],
                    "model": record["correction"]["model"],
                    "seed": record["correction"]["seed"],
                    "operations": json.dumps(record["correction"]["ops"]),
                    "mismatches": json.dumps(record["correction"]["mismatches"]),
                }
            )
            mlflow.set_tags(
                {
                    "dvc_md5": record["dvc"]["md5"],
                    "artifact_uri": record["artifact_uri"],
                }
            )

    if not loader_reads_file_sizes(cfg):
        print(
            "Recipe uses the built-in loader. It resizes every image to data.image_size"
            " and converts channels, so file sizes do not matter. Nothing was changed."
        )
        return 0
    result = correct_published_dataset(
        storage=storage,
        source_uri=source_uri,
        details=details,
        variant_root=variant_root,
        model_name=str(cfg.model.architecture.id),
        name=f"correct_{args.recipe}",
        seed=args.seed,
        register=register_with_script(REGISTER_SCRIPT, args.dvc_repo),
        publish=publish,
        log_run=log_run,
        kinds=args.kinds,
    )
    uri = None if result is None else result[0]
    if uri is None:
        print("The Dataset already fits the model. Nothing was registered.")
        return 0
    print(f"Published {uri}")
    if args.run_parameter:
        write_run_settings(args, result[1])
    print(f"git add {variant_root}.dvc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
