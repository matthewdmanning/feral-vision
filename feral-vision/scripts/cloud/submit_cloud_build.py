"""Run one Cloud Build from this repository's files, through Google's API clients.

Packs the repository's files (tracked plus untracked files that .gitignore does
not exclude), uploads the archive to Cloud Storage, starts the build from a
build config file, waits for it to end, and prints its log.

Usage:
  uv run --frozen python feral-vision/scripts/cloud/submit_cloud_build.py \\
    --project PROJECT --region REGION \\
    --config feral-vision/deploy/cloudbuild.training-image.yaml \\
    --service-account SERVICE_ACCOUNT_EMAIL \\
    [--substitution _NAME=VALUE ...] [--source-bucket BUCKET]

Output:
  stderr  One message per line: [cloud-build] STATUS STEP message.
          STATUS is CHECK, PASS, INFO, RESULT, FAIL, or NEXT.
          The build log follows the RESULT line when Cloud Logging returns it.
  stdout  On exit 0 only: the build ID.

Exit codes:
  0  The build succeeded.
  1  A step failed, or the build ended without success. FAIL names the cause.
  2  Bad arguments.

--source-bucket defaults to PROJECT_cloudbuild, the bucket that Cloud Build's
own CLI uses for source archives. This script never creates a bucket.
Authentication uses sightkit_learn.google_cloud (the agent proxy in a Claude
Code cloud session, Application Default Credentials elsewhere).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml
from google.auth.exceptions import DefaultCredentialsError
from googleapiclient.errors import HttpError

from sightkit_learn.cloud_build import (
    build_log_lines,
    build_name,
    build_request,
    create_build,
    default_source_bucket,
    source_files,
    source_object_name,
    wait_for_build,
    write_source_archive,
)
from sightkit_learn.google_cloud import create_service, upload_file

TOOL = "cloud-build"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def report(status: str, step: str, message: str) -> None:
    """Print one structured message to stderr."""
    print(f"[{TOOL}] {status:<6} {step:<18} {message}", file=sys.stderr)


def fail(step: str, cause: str, next_action: str, code: int = 1) -> int:
    """Report a failure and the action to take, then return the exit code."""
    report("FAIL", step, cause)
    report("NEXT", step, next_action)
    return code


def _http_cause(error: HttpError) -> str:
    return f"{error.status_code} {error.reason}"


def submit(
    *,
    project: str,
    region: str,
    config_path: Path,
    service_account: str,
    substitutions: dict[str, str],
    source_bucket: str,
    root: Path = REPOSITORY_ROOT,
    http: Any = None,
) -> int:
    """Pack, upload, build, and wait. Return the exit code."""
    report("CHECK", "CONFIG", str(config_path))
    try:
        config = yaml.safe_load(config_path.read_text())
    except (OSError, yaml.YAMLError) as error:
        return fail(
            "CONFIG", str(error), "Pass --config with a readable build config file.", 2
        )
    if not isinstance(config, dict) or "steps" not in config:
        return fail(
            "CONFIG", "the file has no steps", "Pass a Cloud Build config file.", 2
        )
    report("PASS", "CONFIG", f"{len(config['steps'])} step(s)")

    report("CHECK", "CREDENTIALS", "Google API clients")
    try:
        storage = create_service("storage", "v1", http=http)
        cloudbuild = create_service("cloudbuild", "v1", http=http)
        logging = create_service("logging", "v2", http=http)
    except (DefaultCredentialsError, KeyError) as error:
        return fail(
            "CREDENTIALS",
            str(error),
            "Check the Google credentials described in docs/agents/cloudops.md.",
        )
    report("PASS", "CREDENTIALS", "clients ready")

    source_object = source_object_name()
    archive_uri = f"gs://{source_bucket}/{source_object}"
    report("CHECK", "SOURCE", f"packing {root.name} and uploading to {archive_uri}")
    with tempfile.TemporaryDirectory() as scratch:
        files = source_files(root)
        archive = write_source_archive(root, files, Path(scratch) / "source.tar.gz")
        try:
            upload_file(storage, archive, archive_uri)
        except HttpError as error:
            return fail(
                "SOURCE",
                _http_cause(error),
                f"Check that gs://{source_bucket} exists and that you can write to it. "
                "Pass --source-bucket for another bucket. Create buckets with Terraform.",
            )
    report("PASS", "SOURCE", f"{len(files)} files uploaded")

    body = build_request(
        config,
        bucket=source_bucket,
        source_object=source_object,
        substitutions=substitutions,
        service_account=f"projects/{project}/serviceAccounts/{service_account}",
    )
    report("CHECK", "BUILD", f"starting in {region}")
    try:
        queued = create_build(cloudbuild, project=project, region=region, body=body)
        build_id = queued["id"]
        report("INFO", "BUILD", f"id={build_id} log={queued.get('logUrl', '')}")
        build = wait_for_build(
            cloudbuild,
            build_name(project, region, build_id),
            on_status=lambda status: report("INFO", "BUILD", f"status={status}"),
        )
    except HttpError as error:
        return fail(
            "BUILD",
            _http_cause(error),
            "Check --project, --region, --service-account, and your Cloud Build access.",
        )

    status = build.get("status", "")
    report("RESULT", "BUILD", f"{status} id={build_id}")
    try:
        for line in build_log_lines(logging, project, build_id):
            print(line, file=sys.stderr)
    except HttpError as error:
        report(
            "INFO",
            "LOG",
            f"log not read ({_http_cause(error)}): {build.get('logUrl', '')}",
        )

    if status != "SUCCESS":
        detail = build.get("failureInfo", {}).get("detail") or build.get(
            "statusDetail", ""
        )
        return fail(
            "BUILD",
            f"the build ended {status}: {detail}".rstrip(": "),
            "Find the first error in the build log. Fix it, then build again.",
        )
    print(build_id)
    return 0


def _substitution(text: str) -> tuple[str, str]:
    name, separator, value = text.partition("=")
    if not separator or not name.startswith("_"):
        raise argparse.ArgumentTypeError(f"expected _NAME=VALUE, got {text!r}")
    return name, value


def main(argv: list[str] | None = None) -> int:
    """Parse options, with defaults from cloud.env.local, and run the build."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT"))
    parser.add_argument("--region", default=os.environ.get("GCP_REGION"))
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--service-account", default=os.environ.get("BUILD_SERVICE_ACCOUNT")
    )
    parser.add_argument(
        "--substitution", type=_substitution, action="append", default=[]
    )
    parser.add_argument(
        "--source-bucket", default=os.environ.get("BUILD_SOURCE_BUCKET")
    )
    args = parser.parse_args(argv)
    for name in ("project", "region", "config", "service_account"):
        if not getattr(args, name):
            option = name.replace("_", "-")
            return fail(
                "ARGS", f"missing --{option}", f"Pass --{option}. Run with --help.", 2
            )
    return submit(
        project=args.project,
        region=args.region,
        config_path=args.config,
        service_account=args.service_account,
        substitutions=dict(args.substitution),
        source_bucket=args.source_bucket or default_source_bucket(args.project),
    )


if __name__ == "__main__":
    raise SystemExit(main())
