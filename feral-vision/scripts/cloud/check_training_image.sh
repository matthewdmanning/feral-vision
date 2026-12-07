#!/usr/bin/env bash
set -euo pipefail

message_tool="training-image-check"
# shellcheck source=script_messages.sh
source "$(dirname "${BASH_SOURCE[0]}")/script_messages.sh"

usage() {
  cat <<'EOF'
Usage:
  scripts/cloud/check_training_image.sh \
    --project PROJECT \
    --region REGION \
    --repository REPOSITORY \
    --image IMAGE

Read-only. Lists the pushes of one image in Artifact Registry, newest first.
Run it BEFORE you say that the training image is "not built", and BEFORE you
start a build. Artifact Registry is the only source of truth: an earlier agent
or session may have built the image already.

Output:
  stderr  One message per line: [training-image-check] STATUS STEP message.
          STATUS is CHECK, PASS, INFO, RESULT, FAIL, or NEXT.
  stdout  On exit 0 only: the newest digest-pinned reference,
          REGION-docker.pkg.dev/PROJECT/REPOSITORY/IMAGE@sha256:DIGEST

Exit codes:
  0  At least one image exists.
  1  No image exists. The repository path is valid.
  2  Bad arguments.
  3  A precondition or the registry call failed. The FAIL line gives the cause.

Defaults come from cloud.env.local (see cloud.env.example); flags override them.
EOF
}

project="${GCP_PROJECT:-}"
region="${GCP_REGION:-}"
repository="${ARTIFACT_REPOSITORY:-}"
image="${TRAINING_IMAGE_NAME:-}"

while (( "$#" )); do
  case "$1" in
    --project) project="${2:?--project requires a value}"; shift 2 ;;
    --region) region="${2:?--region requires a value}"; shift 2 ;;
    --repository) repository="${2:?--repository requires a value}"; shift 2 ;;
    --image) image="${2:?--image requires a value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; fail ARGS "unknown argument: $1" "Run with --help for usage." 2 ;;
  esac
done

require_options project region repository image
readonly path="${region}-docker.pkg.dev/${project}/${repository}/${image}"

report CHECK TOOLING "gcloud on PATH"
command -v gcloud >/dev/null ||
  fail TOOLING "gcloud is not on PATH" "Install the Google Cloud CLI or add its bin folder to PATH." 3
report PASS TOOLING "gcloud found"

report CHECK REPOSITORY "${region}/${repository} exists"
failure_exit_code=3
run_step REPOSITORY \
  "Check --project, --region, and --repository. List repositories: gcloud artifacts repositories list --project ${project}" \
  gcloud artifacts repositories describe "$repository" \
    --location="$region" --project="$project" --format='value(name)'
report PASS REPOSITORY "repository found"

report CHECK IMAGE_LIST "${path} (read-only, newest first)"
run_step IMAGE_LIST \
  "Check the image name and your Artifact Registry read access." \
  gcloud artifacts docker images list "$path" \
    --project="$project" \
    --include-tags \
    --sort-by=~CREATE_TIME \
    --format='csv[no-heading,separator=" | "](package,version,tags,createTime)'
rows="$step_output"

if [[ -z "$rows" ]]; then
  report RESULT IMAGE_LIST "NOT FOUND: no pushes of ${image} in ${repository}"
  report NEXT IMAGE_LIST "Get approval for a build. Then run scripts/cloud/build_training_image.sh."
  exit 1
fi

push_count="$(printf '%s\n' "$rows" | grep -c .)"
report PASS IMAGE_LIST "${push_count} push(es) found"
while IFS= read -r row; do
  report INFO PUSH "$row"
done <<< "$rows"

newest_package="$(printf '%s\n' "$rows" | head -n1 | awk -F' [|] ' '{print $1}')"
newest_digest="$(printf '%s\n' "$rows" | head -n1 | awk -F' [|] ' '{print $2}')"
[[ "$newest_digest" =~ ^sha256:[0-9a-f]{64}$ ]] ||
  fail IMAGE_DIGEST "the newest push has an invalid digest: ${newest_digest}" \
    "Inspect the image in Artifact Registry. Do not use a tag." 3

report RESULT IMAGE_LIST "FOUND: newest digest-pinned reference is on stdout"
printf '%s@%s\n' "$newest_package" "$newest_digest"
