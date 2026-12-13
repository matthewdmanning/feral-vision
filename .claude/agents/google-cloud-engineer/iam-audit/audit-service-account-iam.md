# IAM audit

A read-only audit of service account IAM in one project. The rules are in
[`iam-best-practices.md`](iam-best-practices.md). To add a rule, add a section
there and a `check_<name>` function in `audit_service_account_iam.py`.
To stop a reviewed grant from showing, add an `Accept` line to its rule.

## Run

Find the project first (see `settings.md`). Then run:

```bash
source "$scratch/cloud.env"
run_service_account_iam_audit.sh --project "$PROJECT_ID" --out-dir "$scratch/iam-audit"
```

- The script uses `google-api-python-client` with Application Default
  Credentials (ADC). It makes no `gcloud` calls. Set up ADC once with
  `gcloud auth application-default login`. The project is the quota project.
- It runs in the project environment through `uv run`.
- stdout: the redacted Markdown report. stderr: `[iam-audit] STATUS STEP message`.
- `--out-dir` gets `iam-audit-report.md`, `iam-audit-raw.json`, and
  `iam-audit-map.json`. The raw and map files hold real values. Keep them out
  of the repository.

| Exit | Meaning |
| --- | --- |
| 0 | Report done. Findings do not change the exit code. |
| 2 | Bad arguments, or the reference has no rules |
| 3 | The project policy or service account list could not be read |

## Report contract

Give the report as the script prints it. Do not add other sections.

1. **Table**: one row for each rule. Result is Pass, Warn, Fail, or Not checked.
2. **Recommendations**: actions for Fail and Warn rules without options. Each
   action is a write and needs approval. Do not ask for permission one by one.
3. **Decisions**: only failing rules with two or more `Options`. A decision is
   a choice between options. It is never a request for permission to act.
