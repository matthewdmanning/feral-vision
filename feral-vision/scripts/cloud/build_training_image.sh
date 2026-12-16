#!/usr/bin/env bash
set -euo pipefail

readonly repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
message_tool="training-image"
# shellcheck source=script_messages.sh
source "$(dirname "${BASH_SOURCE[0]}")/script_messages.sh"

usage() {
  cat <<'EOF'
Usage:
  scripts/cloud/build_training_image.sh \
    --project PROJECT \
    --region REGION \
    --repository REPOSITORY \
    --image IMAGE \
    --tag TAG \
    --service-account SERVICE_ACCOUNT_EMAIL

Builds, verifies, and pushes the one canonical GPU training image. The final
line prints the digest-pinned Artifact Registry reference required by Terraform.

FIRST run scripts/cloud/check_training_image.py. The image may already exist.
An image's age does not determine whether a build is needed.

Output:
  stderr  One message per line: [training-image] STATUS STEP message.
          STATUS is CHECK, PASS, INFO, RESULT, FAIL, or NEXT.
          The Cloud Build log also goes to stderr.
  stdout  On exit 0 only: the digest-pinned reference,
          REGION-docker.pkg.dev/PROJECT/REPOSITORY/IMAGE@sha256:DIGEST

Exit codes:
  0  The image is built and pushed. The reference is on stdout.
  1  A step failed. The FAIL line names the step and the cause.
  2  Bad arguments.

Defaults come from cloud.env.local (see cloud.env.example); flags override them.
EOF
}

project="${GCP_PROJECT:-}"
region="${GCP_REGION:-}"
repository="${ARTIFACT_REPOSITORY:-}"
image="${TRAINING_IMAGE_NAME:-}"
tag=""
service_account="${BUILD_SERVICE_ACCOUNT:-}"

while (( "$#" )); do
  case "$1" in
    --project) project="${2:?--project requires a value}"; shift 2 ;;
    --region) region="${2:?--region requires a value}"; shift 2 ;;
    --repository) repository="${2:?--repository requires a value}"; shift 2 ;;
    --image) image="${2:?--image requires a value}"; shift 2 ;;
    --tag) tag="${2:?--tag requires a value}"; shift 2 ;;
    --service-account) service_account="${2:?--service-account requires a value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; fail ARGS "unknown argument: $1" "Run with --help for usage." 2 ;;
  esac
done

require_options project region repository image tag service_account
readonly image_ref="${region}-docker.pkg.dev/${project}/${repository}/${image}:${tag}"
# Moving tag on the same image. Cloud Build reuses its layers as a build cache.
readonly cache_ref="${region}-docker.pkg.dev/${project}/${repository}/${image}:buildcache"

report INFO REMINDER "Run scripts/cloud/check_training_image.py first. The image may already exist."

# Artifact Registry reads use the Python client (ADC). Only the build itself
# needs gcloud: `gcloud builds submit` packs and uploads the source, and it
# signs in with the active gcloud account, not ADC.
check_image() {
  uv run --frozen python "$(dirname "${BASH_SOURCE[0]}")/check_training_image.py" \
    --project "$project" --region "$region" --repository "$repository" \
    --image "$image" "$@"
}

report CHECK TOOLING "gcloud on PATH and one active account (for builds submit)"
command -v gcloud >/dev/null ||
  fail TOOLING "gcloud is not on PATH" "Install the Google Cloud CLI or add its bin folder to PATH."
run_step TOOLING "Run gcloud auth login." \
  gcloud auth list --filter=status:ACTIVE --format='value(account)'
account_count="$(printf '%s\n' "$step_output" | grep -c . || true)"
[[ "$account_count" == 1 ]] ||
  fail TOOLING "${account_count} active accounts, expected 1" "Run gcloud auth login, or gcloud config set account."
report PASS TOOLING "gcloud found, 1 active account"

report CHECK ARTIFACT_REGISTRY "${region}/${repository} exists"
# Exit 0 or 1 means the repository exists; 2 or 3 means it does not, or the read failed.
check_status=0
check_image >/dev/null || check_status=$?
(( check_status <= 1 )) ||
  fail ARTIFACT_REGISTRY "the repository check failed (exit ${check_status}). Its FAIL line is above." \
    "Check --project, --region, and --repository."
report PASS ARTIFACT_REGISTRY "repository found"

report CHECK CLOUD_BUILD "building ${image_ref} (log follows on stderr)"
cd "$repository_root"
gcloud builds submit . \
  --project="$project" \
  --region="$region" \
  --quiet \
  --service-account="projects/${project}/serviceAccounts/${service_account}" \
  --config=feral-vision/deploy/cloudbuild.training-image.yaml \
  --substitutions="_TRAINING_IMAGE=${image_ref},_CACHE_IMAGE=${cache_ref}" >&2 ||
  fail CLOUD_BUILD "Cloud Build failed. The build log is above." \
    "Find the first error in the log. Fix it, then build again with a new --tag."
report PASS CLOUD_BUILD "build, image check, and push completed"

report CHECK IMAGE_DIGEST "resolving the pushed digest"
reference="$(check_image --tag "$tag")" ||
  fail IMAGE_DIGEST "Artifact Registry has no push of ${image_ref}" \
    "Check that ${image_ref} exists in Artifact Registry."
digest="${reference##*@}"
[[ "$reference" == "${region}-docker.pkg.dev/${project}/${repository}/${image}@"* &&
   "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] ||
  fail IMAGE_DIGEST "Artifact Registry returned an invalid digest for ${image_ref}: ${reference}" \
    "Inspect the image in Artifact Registry. Do not use the tag as a Terraform input."
report PASS IMAGE_DIGEST "$digest"

report RESULT IMAGE_DIGEST "BUILT: digest-pinned reference is on stdout"
printf '%s\n' "$reference"
