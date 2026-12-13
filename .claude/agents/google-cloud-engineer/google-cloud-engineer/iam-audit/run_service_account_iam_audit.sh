#!/usr/bin/env bash
# Read-only IAM audit. Usage:
#   run_service_account_iam_audit.sh --project <project_id> --out-dir <scratch dir> [--reference <md>]
# Makes one gcloud call for a token. All other reads are REST in one process.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
reference="$here/iam-best-practices.md"
project="" out_dir=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) project="$2"; shift 2 ;;
    --out-dir) out_dir="$2"; shift 2 ;;
    --reference) reference="$2"; shift 2 ;;
    *) echo "[iam-audit] FAIL ARGS unknown flag $1" >&2; exit 2 ;;
  esac
done
[[ -n "$project" && -n "$out_dir" ]] || { echo "[iam-audit] FAIL ARGS --project and --out-dir are required" >&2; exit 2; }
command -v gcloud >/dev/null || { echo "[iam-audit] FAIL TOOLING gcloud is not on PATH" >&2; exit 3; }

umask 077
mkdir -p "$out_dir"
token="$out_dir/.token"
trap 'rm -f "$token"' EXIT
printf '%s' "$(gcloud auth print-access-token | tr -d '\r')" > "$token"
python -I "$here/audit_service_account_iam.py" --project "$project" --token-file "$token" \
  --reference "$reference" --out-dir "$out_dir"