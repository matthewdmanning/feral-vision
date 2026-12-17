"""Find the newest push of the training image in Artifact Registry.

Read-only. Run it BEFORE you say that the training image is "not built", and
BEFORE you start a build. Artifact Registry is the only source of truth: an
earlier agent or session may have built the image already.

Usage:
  uv run --frozen python scripts/cloud/check_training_image.py \\
    --project PROJECT --region REGION --repository REPOSITORY --image IMAGE

Output:
  stderr  One message per line: [training-image-check] STATUS STEP message.
          STATUS is CHECK, PASS, INFO, RESULT, FAIL, or NEXT.
  stdout  On exit 0 only: the newest digest-pinned reference,
          REGION-docker.pkg.dev/PROJECT/REPOSITORY/IMAGE@sha256:DIGEST

Exit codes:
  0  At least one image exists.
  1  No image exists. The repository path is valid.
  2  Bad arguments.
  3  Credentials or a registry call failed. The FAIL line gives the cause.

Defaults come from cloud.env.local (see cloud.env.example); flags override them.
Authentication uses Application Default Credentials.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Any

from google.auth.exceptions import DefaultCredentialsError
from googleapiclient.errors import HttpError

from sightkit_learn.google_cloud import (
    CLOUD_PLATFORM_READ_ONLY,
    create_service,
    execute,
    list_items,
    repository_name,
)

TOOL = "training-image-check"
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def report(status: str, step: str, message: str) -> None:
    """Print one structured message to stderr."""
    print(f"[{TOOL}] {status:<6} {step:<18} {message}", file=sys.stderr)


def fail(step: str, cause: str, next_action: str, code: int) -> int:
    """Report a failure and the action to take, then return the exit code."""
    report("FAIL", step, cause)
    report("NEXT", step, next_action)
    return code


def check_training_image(
    project: str,
    region: str,
    repository: str,
    image: str,
    *,
    tag: str | None = None,
    http: Any = None,
) -> int:
    """Print the newest digest-pinned reference and return the exit code.

    With ``tag``, only the push that carries that tag counts.
    """
    path = f"{region}-docker.pkg.dev/{project}/{repository}/{image}"
    repo = repository_name(project, region, repository)

    report("CHECK", "CREDENTIALS", "Application Default Credentials")
    try:
        registry = create_service(
            "artifactregistry", "v1", scopes=(CLOUD_PLATFORM_READ_ONLY,), http=http
        )
    except DefaultCredentialsError as error:
        return fail(
            "CREDENTIALS",
            str(error),
            "Set up Application Default Credentials; see docs/agents/cloudops.md.",
            3,
        )
    report("PASS", "CREDENTIALS", "credentials found")

    repositories = registry.projects().locations().repositories()
    report("CHECK", "REPOSITORY", f"{region}/{repository} exists")
    try:
        execute(repositories.get(name=repo))
    except HttpError as error:
        return fail(
            "REPOSITORY",
            f"{error.status_code} {error.reason}",
            f"Check --project, --region, and --repository. Repositories are under "
            f"projects/{project}/locations/{region}.",
            3,
        )
    report("PASS", "REPOSITORY", "repository found")

    report("CHECK", "IMAGE_LIST", f"{path} (read-only, newest first)")
    try:
        images = list_items(
            repositories.dockerImages(), "list", "dockerImages", parent=repo
        )
    except HttpError as error:
        return fail(
            "IMAGE_LIST",
            f"{error.status_code} {error.reason}",
            "Check the image name and your Artifact Registry read access.",
            3,
        )
    pushes = sorted(
        (
            item
            for item in images
            if item.get("uri", "").startswith(f"{path}@")
            and (tag is None or tag in item.get("tags", []))
        ),
        key=lambda item: item.get("uploadTime", ""),
        reverse=True,
    )
    if not pushes:
        wanted = image if tag is None else f"{image}:{tag}"
        report(
            "RESULT", "IMAGE_LIST", f"NOT FOUND: no pushes of {wanted} in {repository}"
        )
        report(
            "NEXT",
            "IMAGE_LIST",
            "Get approval for a build. Then run scripts/cloud/build_training_image.sh.",
        )
        return 1

    report("PASS", "IMAGE_LIST", f"{len(pushes)} push(es) found")
    for item in pushes:
        report(
            "INFO",
            "PUSH",
            f"{item['uri']} | {','.join(item.get('tags', []))} | {item.get('uploadTime', '')}",
        )

    newest = pushes[0]["uri"]
    digest = newest.rsplit("@", 1)[1]
    if not DIGEST.fullmatch(digest):
        return fail(
            "IMAGE_DIGEST",
            f"the newest push has an invalid digest: {digest}",
            "Inspect the image in Artifact Registry. Do not use a tag.",
            3,
        )
    report("RESULT", "IMAGE_LIST", "FOUND: newest digest-pinned reference is on stdout")
    print(newest)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse options, with defaults from cloud.env.local, and run the check."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--project", default=os.environ.get("GCP_PROJECT"))
    parser.add_argument("--region", default=os.environ.get("GCP_REGION"))
    parser.add_argument("--repository", default=os.environ.get("ARTIFACT_REPOSITORY"))
    parser.add_argument("--image", default=os.environ.get("TRAINING_IMAGE_NAME"))
    parser.add_argument("--tag", help="count only the push that carries this tag")
    args = parser.parse_args(argv)
    for name in ("project", "region", "repository", "image"):
        if not getattr(args, name):
            return fail(
                "ARGS",
                f"missing --{name}",
                f"Pass --{name}. Run with --help for usage.",
                2,
            )
    return check_training_image(
        args.project, args.region, args.repository, args.image, tag=args.tag
    )


if __name__ == "__main__":
    raise SystemExit(main())
