# Parameter Manager for the detection training VM: Terraform and startup script

Date: 2026-11-04. Scope: research only. No repo code changed.

## Recommendation

- Fetch the rendered parameter at boot, in the startup script. Do not use the render data source in Terraform.
- Pass only non-secret names to the template: parameter ID and a pinned version ID.
- Use the GA command `gcloud parametermanager parameters versions render`. Use `--format='value(renderedPayload)'` and decode with `base64 -d`.
- Parse the YAML with PyYAML inside the training image. Read the pairs into env vars. Pass them to `docker run` by name only.
- Keep the `secretAccessor` grants for the parameter principal in the operator runbook. Do not put them in the per-run detection root.
- Keep the `cloud-platform` scope. You do not need other scopes.

## Repo facts (read in this session)

| Fact | Location |
| --- | --- |
| Provider `hashicorp/google`, constraint `~> 8.0`. No `google-beta`. | `feral-vision/terraform/runs/detection/terraform.tf:9-12` |
| Locked provider version `8.7.0` | `feral-vision/terraform/runs/detection/.terraform.lock.hcl:4-6` |
| State backend is `local` (`terraform.tfstate`) | `terraform.tf:4-6` |
| Startup script goes in `metadata_startup_script` through `templatefile` | `main.tf:45-56` |
| VM scope is `["cloud-platform"]` | `main.tf:94-97` |
| Script uses `set -euo pipefail`. It has no `set -x`. | `templates/trainer_startup.sh.tftpl:12` |
| Image installs `google-cloud-cli` from apt with no version pin | `feral-vision/deploy/Dockerfile.gcp:18-23` |
| `pyyaml` 6.0.3 is in the lock. The image runs `uv sync --frozen --no-dev`. | `uv.lock:4320-4321`, `Dockerfile.gcp:41` |

## 1. Terraform resources and data sources

All items below are in the GA `google` provider. No doc page at v8.7.0 has a beta notice. Source: provider docs at tag v8.7.0 [S1-S4], file tree at v8.7.0 [S5].

| Kind | Name | Required arguments | Notes |
| --- | --- | --- | --- |
| Resource | `google_parameter_manager_parameter` | `parameter_id` | Optional `format` (`UNFORMATTED`, `YAML`, `JSON`), `labels`, `kms_key`, `tags`, `project`, `deletion_policy`. Output `policy_member`. |
| Resource | `google_parameter_manager_parameter_version` | `parameter`, `parameter_version_id`, `parameter_data` | From the provider doc example [S2, Context7]. |
| Data source | `google_parameter_manager_parameter` | `parameter_id` | "See google_parameter_manager_parameter resource for details of all the available attributes." [S3] |
| Data source | `google_parameter_manager_parameter_version` | `parameter`, `parameter_version_id` | Returns raw `parameter_data` (the `__REF__` links, not secrets). |
| Data source | `google_parameter_manager_parameter_version_render` | `parameter`, `parameter_version_id` | Returns `rendered_parameter_data`. Both data fields are `Sensitive: true` in the Go schema [S6]. |
| Other | `google_parameter_manager_parameters`, regional variants, `google_parameter_manager_template` | n/a | Not needed here. |
| IAM | none for parameters | n/a | No `google_parameter_manager_parameter_iam_*` file exists at v8.7.0 [S5]. |
| Ephemeral | none for Parameter Manager | n/a | No ephemeral resource doc exists at v8.7.0 [S5]. |

- `policy_member` sub-fields [S1]:
  - `iam_policy_uid_principal`: `principal://parametermanager.googleapis.com/projects/{{project}}/uid/locations/global/parameters/{{uid}}`
  - `iam_policy_name_principal`: `principal://parametermanager.googleapis.com/projects/{{project}}/name/locations/global/parameters/{{parameter_id}}`
- Minimum provider version: 6.28.0. The CHANGELOG lists the render data source under `## 6.28.0 (Apr 1, 2025)` [S7]. The resource `.go` files first appear at tag v6.28.0, not at v6.20.0 [S5].
  - Earlier CHANGELOG entries (6.17.0 to 6.20.0) also name these resources. Their GA status is **Unverified**. This does not matter: the lock is 8.7.0.
- Render data source role note [S4]: "the principal of the parameter must be provided with the" Secret Manager Secret Accessor role.

## 2. Plan-time data source or boot-time fetch

Recommend the boot-time fetch.

| Risk | Data source at plan time | Fetch at boot |
| --- | --- | --- |
| Secrets in state | Yes. The provider stores `rendered_parameter_data` in state as a string [S6]. State here is a local plaintext file. | No |
| Secrets in plan file | Yes. "Terraform stores values with the `sensitive` argument in both state and plan files" [S8]. | No |
| Secrets in CLI output | Hidden. `sensitive` "only redacts values in CLI and UI output" [S8, summarized by fetch tool]. | No |
| Secrets in instance metadata | Yes, if you template them into `metadata_startup_script`. "any process that can query the metadata URL, has access to all values in the metadata server" [S9]. | No. Only names are in metadata. |
| Who needs render access | The operator identity | The VM SA, which has `parameterAccessor` already |
| Rotation | New secret needs a new `terraform apply` | New version ID only |

- Ephemeral values avoid state ("Terraform omits them from state and plan files entirely" [S8]). The provider has no ephemeral Parameter Manager resource [S5]. Also, an ephemeral value cannot go into `metadata_startup_script` without the metadata problem above.
- Users with `compute.instances.get` can read metadata: **Unverified**. The metadata page [S9] does not mention it.

## 3. Startup-script fetch method

### gcloud (recommended)

- Command is GA. Synopsis [S10]: `gcloud parametermanager parameters versions render (PARAMETER_VERSION : --location=LOCATION --parameter=PARAMETER)`.
- Example [S10]: `gcloud parametermanager parameters versions render my-parameter-version --parameter=my-parameter --location=global`.
- Output fields are `parameterVersion`, `payload`, `renderedPayload`. "Rendered Payload: the key-value pairs with actual secret values as a Base64-encoded string." [S11]
- Get only the payload: add `--format='value(renderedPayload)'`, then pipe to `base64 -d`. The field name comes from [S11]. `--format` with `value(...)` is a gcloud-wide flag [Context7, S12]. This exact command was not run against a real parameter: **Unverified** in practice.
- Caller role: `roles/parametermanager.parameterAccessor`. It holds only `parametermanager.parameterversions.render` plus project get/list [S13]. The VM SA therefore cannot `describe` or `list` versions. It can only render.

### REST with curl (fallback)

- `GET https://parametermanager.googleapis.com/v1/{name=projects/*/locations/*/parameters/*/versions/*}:render` [S14].
- Scope `https://www.googleapis.com/auth/cloud-platform`. Permission `parametermanager.parameterVersions.render` [S14].
- `renderedPayload` is "A base64-encoded string" [S14].
- The guide uses `Authorization: Bearer $(gcloud auth print-access-token)` [S11]. A metadata-server token path is **Unverified** (not fetched in this session).
- Do not use curl here. A token on the curl command line is visible in the process list. gcloud is already in the image.

### Which version

- Pin the version ID. Pass it as a non-secret Terraform variable into the template.
- The render guide says "specify either a version ID or use `latest` to access the most recent version" [S11].
- Reason to pin: `latest` changes when an operator adds a version. The reviewed plan would then not match the run. The VM SA also cannot list versions to record which one `latest` was [S13].

### Does the container gcloud support the group

- The local gcloud is `Google Cloud SDK 592.0.0`. It has the GA command. Help output was checked in this session.
- The image installs an unpinned `google-cloud-cli` [`Dockerfile.gcp:23`]. A recent build will have the group. The first gcloud release with the GA group is **Unverified**. Web search found only "517.0.0 ... `gcloud parametermanager [beta]` ... publicly available" [S15, Web search].
- Check one built image (read-only, local):
  - `docker run --rm --entrypoint gcloud IMAGE version`
  - `docker run --rm --entrypoint gcloud IMAGE parametermanager parameters versions render --help`

## 4. YAML to env vars without leaks

Rules:

- Keep `set -x` out of the script. Do not add `checkpoint` lines that print values.
- Keep values in memory. Do not write a `--env-file` or a temp file.
- Pass the values to `docker run` as `-e NAME` with no `=value`. Docker then reads the value from the caller's env, so the value is not in the command line.
- Check each required name after the loop. `set -e` and `pipefail` do not catch a failure inside `< <(...)`.
- In the `.tftpl` file, escape `${` as `$${`. The snippet below uses `$${` where needed.

Sketch (not run; names are placeholders):

```bash
readonly env_parameter="${env_parameter}"                  # fv-env-<stage>
readonly env_parameter_version="${env_parameter_version}"  # pinned version ID

# Reads a flat YAML mapping on stdin and writes NUL-separated KEY, VALUE pairs.
read -r -d '' parse_env_yaml <<'PY' || true
import re, sys, yaml
for key, value in yaml.safe_load(sys.stdin).items():
    if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
        sys.exit("invalid env name in parameter")
    sys.stdout.write(f"{key}\0{value}\0")
PY

stage="load_env_parameter"
checkpoint "starting parameter=$env_parameter version=$env_parameter_version"
while IFS= read -r -d '' key && IFS= read -r -d '' value; do
  export "$key=$value"
done < <(
  in_container gcloud parametermanager parameters versions render \
      "$env_parameter_version" --parameter="$env_parameter" --location=global \
      --format='value(renderedPayload)' \
    | base64 -d \
    | docker run --rm -i --entrypoint /workspace/.venv/bin/python \
        "$training_image" -c "$parse_env_yaml"
)
: "$${HF_TOKEN:?}" "$${GITHUB_TOKEN:?}"   # error text names the variable, not the value
checkpoint "passed"

# Later, in the train step: add -e HF_TOKEN -e GITHUB_TOKEN (names only).
```

- The env key names inside the YAML are not known from the repo. `HF_TOKEN` and `GITHUB_TOKEN` are assumptions.
- `/workspace/.venv/bin/python` assumes uv's default project venv path. **Unverified** for the built image.
- Residual exposure: root on the VM can read container env with `docker inspect`. This is the same trust level as the metadata server.
- Simpler option: fetch inside the training container (`container_train.sh`). The container already has gcloud and Python. The host script then never holds the values.

## 5. Grant `secretAccessor` to the parameter principal from Terraform

- Yes, it is possible. Use `google_secret_manager_secret_iam_member` with `secret_id`, `role`, `member` (all required [S16]).
  - Set `member` to `data.google_parameter_manager_parameter.<name>.policy_member[0].iam_policy_uid_principal`. The data source exposes the resource attributes [S3].
  - The Google guide grants the role with the member `principal://parametermanager.googleapis.com/projects/PROJECT_NUMBER/uid/locations/global/parameters/PARAMETER_UID` [S17].
  - The provider IAM doc does not list this `principal://` form. It lists only a workforce-pool `principal://` example [S16]. Provider acceptance of this member: **Unverified**.
- Per-parameter IAM: none. "You can't grant IAM roles at a resource level for Parameter Manager." [S13] The provider has no parameter IAM resource [S5].
  - The parameter can still be a member on other resources. Parameters can "Be granted IAM roles using the resource's principal identifier." [S13]
  - The render guide says you can grant `parameterAccessor` "on the parameter, project, folder, or organization" [S11]. This conflicts with [S13]. Treat project level as the safe choice.
- Do not put this grant in `runs/detection`. That root is per run. A `terraform destroy` of a run would remove the grant.
- The VM SA itself does not need `secretAccessor`. The guides grant it only to the parameter [S4, S17]. A statement that the caller needs no secret role was not found: **Unverified**.

## 6. OAuth scopes

- `cloud-platform` is enough. The render method lists only "<https://www.googleapis.com/auth/cloud-platform>" [S14].
- `main.tf:96` already sets it. Secret resolution happens server-side under the parameter principal [S4, S17].

## Sources

- [S1] Provider doc, resource `parameter_manager_parameter`, v8.7.0: <https://raw.githubusercontent.com/hashicorp/terraform-provider-google/v8.7.0/website/docs/r/parameter_manager_parameter.html.markdown> (full page)
- [S2] Provider doc, resource `parameter_manager_parameter_version`: via Context7 `/hashicorp/terraform-provider-google` (snippets only)
- [S3] Provider doc, data source `parameter_manager_parameter`, v8.7.0: <https://raw.githubusercontent.com/hashicorp/terraform-provider-google/v8.7.0/website/docs/d/parameter_manager_parameter.html.markdown>
- [S4] Provider doc, data source `parameter_manager_parameter_version_render`, v8.7.0: <https://raw.githubusercontent.com/hashicorp/terraform-provider-google/v8.7.0/website/docs/d/parameter_manager_parameter_version_render.html.markdown> (fetch tool summarized; quotes capped at 125 characters)
- [S5] Provider git tree at v8.7.0, v6.28.0, v6.20.0 via `gh api repos/hashicorp/terraform-provider-google/git/trees/...`
- [S6] Provider source, `google/services/parametermanager/data_source_parameter_manager_parameter_version_render.go`, v8.7.0
- [S7] Provider `CHANGELOG.md` at v8.7.0
- [S8] Terraform, Manage sensitive data: <https://developer.hashicorp.com/terraform/language/manage-sensitive-data>
- [S9] Compute Engine, About VM metadata: <https://docs.cloud.google.com/compute/docs/metadata/overview>
- [S10] gcloud reference, `parametermanager parameters versions render`: <https://docs.cloud.google.com/sdk/gcloud/reference/parametermanager/parameters/versions/render> (also matched local `--help`, SDK 592.0.0)
- [S11] Parameter Manager, Render secrets referenced within a parameter version: <https://docs.cloud.google.com/secret-manager/parameter-manager/docs/render-parameter-version>
- [S12] gcloud accessibility and output flags (Context7 `/websites/cloud_google_sdk`): <https://docs.cloud.google.com/sdk/docs/enabling-accessibility-features>
- [S13] Parameter Manager, Access control: <https://docs.cloud.google.com/secret-manager/parameter-manager/docs/access-control>
- [S14] REST `projects.locations.parameters.versions.render`: <https://docs.cloud.google.com/secret-manager/parameter-manager/docs/reference/rest/v1/projects.locations.parameters.versions/render>
- [S15] Web search: Google Cloud CLI 517.0.0 announcement: <https://groups.google.com/g/google-cloud-sdk-announce/c/SwEFslBFKBM> (not opened; search summary only)
- [S16] Provider doc, `secret_manager_secret_iam`, v8.7.0: <https://raw.githubusercontent.com/hashicorp/terraform-provider-google/v8.7.0/website/docs/r/secret_manager_secret_iam.html.markdown>
- [S17] Parameter Manager, Reference secrets in a parameter: <https://docs.cloud.google.com/secret-manager/parameter-manager/docs/reference-secrets-in-parameter>

Notes on fetches:

- registry.terraform.io pages returned only the title (JavaScript page). The GitHub doc sources at the locked tag replaced them.
- The fetch tool summarizes pages. Quotes above are short excerpts from those summaries.
