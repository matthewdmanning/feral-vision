#!/usr/bin/env bash
# Read-only IAM audit. Usage:
#   run_service_account_iam_audit.sh --project <project_id> --out-dir <scratch dir> [--reference <md>]
# Uses Application Default Credentials. All reads run in one Python process.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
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
command -v uv >/dev/null || { echo "[iam-audit] FAIL TOOLING uv is not on PATH" >&2; exit 3; }

umask 077
mkdir -p "$out_dir"
uv run --frozen --project "$repo" python -I "$here/audit_service_account_iam.py" \
  --project "$project" --reference "$reference" --out-dir "$out_dir"
