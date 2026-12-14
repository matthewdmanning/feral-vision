# Training image scripts

Use these scripts for the training image. Do not rebuild their steps with
your own `gcloud` commands. Both scripts are in `feral-vision/scripts/cloud/`.

## Inputs

Pass every value as a flag. Do not rely on the defaults from `cloud.env.local`.

| Flag | Source |
| --- | --- |
| `--project` | `$PROJECT_ID` from `$scratch/cloud.env` (see `settings.md`) |
| `--region` | The Artifact Registry location. It is not `GCS_REGION`. |
| `--repository` | The Docker repository in that location |
| `--image` | The training image package name |

Find the location and repository with one read:
`gcloud artifacts repositories list --project "$PROJECT_ID" --filter=format=DOCKER --format='value(name)'`.
Find the image name with one read:
`gcloud artifacts packages list --repository "$repository" --location "$region" --project "$PROJECT_ID" --format='value(name)'`.
More than one candidate: ask the user. Do not guess.

## Output contract (both scripts)

- **stderr**: one message per line, `[<tool>] STATUS STEP message`.
  - `CHECK`: a step starts. `PASS`: the step passed.
  - `INFO`: detail, for example one line for each image push.
  - `RESULT`: the outcome.
  - `FAIL`: the step that failed and the cause, from the API or `gcloud` error.
  - `NEXT`: the action to take after a `FAIL` or a `NOT FOUND`.
- **stdout**: on exit 0 only, one line: `<region>-docker.pkg.dev/<project>/<repository>/<image>@sha256:<digest>`.

Report the `RESULT`, `FAIL`, and `NEXT` lines. Use placeholders for values.

## check_training_image.py

Read-only. Run it before you say that the image exists or is missing, and
before every build. Run it again after every build. It reads Artifact Registry
through the Python client with Application Default Credentials, not `gcloud`.

```bash
source "$scratch/cloud.env"
uv run --frozen python feral-vision/scripts/cloud/check_training_image.py \
  --project "$PROJECT_ID" --region "$region" \
  --repository "$repository" --image "$image"
```

| Exit | Meaning | Your action |
| --- | --- | --- |
| 0 | `FOUND`. The newest digest-pinned reference is on stdout. | Report it. Terraform takes this reference. |
| 1 | `NOT FOUND`. The repository exists, but has no pushes of the image. | Propose a build for approval (step 4). |
| 2 | Bad arguments | Fix the flags. Read the `FAIL` line. |
| 3 | A precondition or the registry read failed | Report `FAIL` and `NEXT`. Do not report "not built". |

Image age and repository commit dates do not show that a build is needed.

## build_training_image.sh

A write: it runs Cloud Build and pushes an image. It needs approval (step 4).
Run the check first. The build adds `--tag` (a new, unique tag) and
`--service-account` (the Cloud Build service account email). Ask the user for
the service account in the approval when you cannot find it.

```bash
source "$scratch/cloud.env"
feral-vision/scripts/cloud/build_training_image.sh \
  --project "$PROJECT_ID" --region "$region" \
  --repository "$repository" --image "$image" \
  --tag "$tag" --service-account "$build_service_account"
```

| Exit | Meaning | Your action |
| --- | --- | --- |
| 0 | `BUILT`. The digest-pinned reference is on stdout. | Run the check again to verify. |
| 1 | A step failed. `FAIL` names the step: `TOOLING`, `ARTIFACT_REGISTRY`, `CLOUD_BUILD`, or `IMAGE_DIGEST`. | Report `FAIL` and `NEXT`. For `CLOUD_BUILD`, quote the first error in the build log. |
| 2 | Bad arguments | Fix the flags. |

- Blast radius: Cloud Build minutes and one more image in the repository. Name
  the cost. Waste control: propose to delete images that no run uses (see
  `assets.md`).
- Never pass a tag to Terraform. Pass the digest-pinned reference.
