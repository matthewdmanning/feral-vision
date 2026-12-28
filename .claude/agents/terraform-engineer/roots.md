# Terraform roots and assets

Reference for the systems Terraform owns in Feral Vision. The operations that
act on them live in [`terraform-engineer.md`](../terraform-engineer.md).

## Toolchain

Terraform 1.16 or later within 1.x. Google provider 8.x. Each root locks its
provider version and checksums independently.

## Training VM root: `feral-vision/terraform/runs/training_vm/`

The **only** GPU training root. It manages one disposable training VM, reused
only after the previous instance is gone. Every run goes through this root;
copies per run and sibling GPU roots are banned.

- **Shape**: machine, GPU, and Local SSD are fixed in `locals.tf`. The training
  recipe comes from `run_config_name` in Parameter Manager. Add a variable only when a deployment truly varies between runs.
- **Scope**: the one `google_compute_instance` and its data sources. Shared
  IAM, firewall, registry, bucket, and network resources live outside it.
- **Network**: the VM attaches to an existing auto-mode VPC and gets an
  ephemeral external address from an empty `access_config` block.
  - The root names no subnetwork, so the VPC must be auto-mode. The
    `google_compute_network` data source does not expose the mode;
    `preflight.py` checks `autoCreateSubnetworks` before every apply.
  - Review existing firewall policy for an externally addressed VM.
  - **Hard ban**: no file creates, imports, manages, reads, or names a
    subnetwork, Cloud Router, or Cloud NAT. A network failure is fixed outside
    Terraform, never with a router, NAT, firewall, or subnetwork in this root.

| File | Contents |
| --- | --- |
| `terraform.tf` | Terraform version, provider requirements, local state backend |
| `providers.tf` | Provider configuration |
| `locals.tf` | Local values, including the fixed machine and GPU shape |
| `main.tf` | Data sources and the one `google_compute_instance` |
| `variables.tf` | Input variables, alphabetical |
| `outputs.tf` | Outputs, alphabetical |
| `templates/` | VM startup script template |
| `.terraform.lock.hcl` | Provider lock |

### State and inputs

- **State**: a local `terraform.tfstate` in the root directory, not a backend
  bucket. Local state, `.terraform/`, and saved plans are private. No other
  root shares this state file. Preflight runs `init -reconfigure` and migrates
  no remote state.
- **Bucket inputs**: preflight reads `TRAINING_DATA_BUCKET_URI` from the
  repository-root `.env.local`, strips the URI scheme and a trailing slash, and passes
  it as `bucket_name`. `TRAINING_OUTPUT_BUCKET_URI` sets `artifact_prefix` to
  its `/runs` prefix; Terraform adds the recipe name. Both override variable-file and command-line
  values and are redacted from reports. Refer to them by key name only.

### Dataset Artifact boundary

Terraform selects an already-published Dataset Artifact. Startup requires the
published `dataset-artifact.json` and the generation-pinned annotation object.
Dataset versioning and DVC publication stay upstream, off the training VM.

## Dataset bucket root: `feral-vision/terraform/buckets/dataset/`

Dataset-only bucket: versioning off, soft delete, Object Retention Lock, its
own `gcs` backend prefix, and a `prevent_destroy` lifecycle rule.

## Test root: `feral-vision/terraform/tests/`

Mocked-provider plan tests for the two roots above. The starter-template copy
lives in `src/templates/terraform/tests/`.

## Lock files

Commit all three `.terraform.lock.hcl` files. An `init` on another operating
system can add platform hashes; commit that change on purpose, after review.
