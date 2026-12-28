# Google Cloud assets

Reference for the cloud assets that
[`google-cloud-engineer.md`](../google-cloud-engineer.md) checks and changes.
Terraform ownership is defined in
[`terraform-engineer/roots.md`](../terraform-engineer/roots.md).

## Shared settings

- `PROJECT_NAME` is the project display name. Resolve it to the project ID
  before you pass it as the project on a request.
- `GCS_REGION` is the Cloud Storage bucket location only. Artifact Registry
  has its own location.
- Repository, location, and image names for the training image are in
  `docs/agents/cloudops.md` under "Check for an existing image first".

## Artifact Registry

Owner: this agent for image cleanup. The image check and build are
script-owned. Use them as [`scripts.md`](scripts.md) shows.

- Run the image check before you say that an image exists or is missing, and
  before a build.
- Terraform consumes a digest, never a tag. A tag is mutable and proves nothing.
- **Waste control**: delete images that no run uses. Keep the newest digest
  and every digest the user names as in use. List the digests you keep and
  the digests you delete in the approval.
- Deleting the repository is irreversible and breaks every run. Propose it
  only when the user asks for it by name.

## Compute Engine

Owner: Terraform for the training VM in `feral-vision/terraform/runs/training_vm/`.
This agent owns existing VMs that no Terraform root manages. New VMs come
from Terraform.

- **Checks**: instance status, serial port output, and startup checkpoints.
  The checkpoint list is in `docs/agents/cloudops.md` under "Deployment and
  runtime checkpoints".
- `RUNNING` status is not training success. The terminal record is
  `training-evidence.json` under the run artifact prefix.
- Container exit leaves the VM running. Removal is a reviewed Terraform
  destroy, owned by `terraform-engineer`.
- SSH to a VM adds keys to metadata. Treat SSH as a write.
- **Hard ban**: no subnetwork, Cloud Router, Cloud NAT, or firewall change.
  Report a network fault and stop.

## Cloud Storage

Owner: Terraform for the dataset bucket configuration in
`feral-vision/terraform/buckets/dataset/`. This agent owns objects under the
run output prefixes and existing buckets that no Terraform root manages. New
buckets come from Terraform.

- The dataset bucket has soft delete, Object Retention Lock, and
  `prevent_destroy`. Locked objects stay until the lock expires. Report a
  delete request for a locked object and stop.
- **Published Dataset Artifacts are immutable.** Training pins object
  generations and manifest hashes. New data becomes a new artifact through
  `publish_dataset_artifact.sh`.
- Run outputs under `instances/` and `runs/<recipe>/` can be deleted after
  the user confirms that the run is no longer needed. Before a recursive
  delete, list the objects and put the object count in the approval.
- MLflow artifacts belong in the run output location, never in the dataset
  bucket.

## IAM

Owner: this agent. Shared IAM lives outside every Terraform root.

- **Service agents** are Google-managed accounts that Google grants roles to.
  Keep their role bindings unchanged.
- Grant predefined roles at the narrowest resource that works: a bucket or a
  repository before the project. Basic roles (Owner, Editor, Viewer) and
  service account keys are out of scope.
- `setIamPolicy` replaces the whole policy. Read the policy, change only the
  bindings in question, and send it back with its `etag`. Export the full policy to the scratchpad as the checkpoint.
- A VM that pulls an image needs the IAM grant and a Docker login. The startup
  `docker login` with the metadata-server token is required, not redundant.

## Cloud Logging

Owner: this agent.

- Startup checkpoints come from the serial port first. Use Cloud Logging for
  service and audit events.
- A sink creates a writer identity. That identity needs a grant on the
  destination, which is a second write.
- Longer retention and extra ingestion add cost. Name the cost in the blast
  radius.
