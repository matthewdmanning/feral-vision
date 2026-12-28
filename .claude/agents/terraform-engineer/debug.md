# Debug a failed Terraform run

Read `docs/agents/cloudops.md` sections "Canonical GPU training path" and
"Deployment and runtime checkpoints", and `feral-vision/terraform/preflight/README.md`.

1. Get the failure output. Ask the operator for the report path or pasted text:
   `preflight-report.txt`, `preflight-report.json`, `deploy_training_vm.sh` output,
   serial output, or `training-evidence.json`.
2. Find the **first red checkpoint**. Treat later red checkpoints as symptoms of it.
3. Find its layer:

   | First red checkpoint | Layer | Look at |
   | --- | --- | --- |
   | `LOCAL_TOOLING` | Operator host | Terraform and Python on `PATH` |
   | `REPOSITORY_CHECKS` | Repository drift | No Run Recipe; duplicate Dockerfile or entrypoint; DVC in startup |
   | `STATIC_TERRAFORM` | HCL | `fmt`, `validate`, startup template render |
   | `TERRAFORM_PLAN`, `PLAN_CHECKS` | HCL or inputs | Plan action, resource count, VM shape, missing Run Recipe file |
   | `GCP_PREREQUISITES` | Live project | Quota, VPC mode, service account, image digest, Dataset Artifact |
   | `ARTIFACT_WRITE_PROBE` | IAM | Output bucket write access |
   | `MANIFEST` | Plan handoff | Plan changed after preflight; preflight again |
   | `TERRAFORM_APPLY` | Provider or API | Error text, zone capacity, API enablement |
   | `INSTANCE` | Compute Engine | VM status, zone capacity |
   | `TRAINING` with `failed_stage` | VM startup or container | Serial output; `runs/training_vm/templates/` |
   | `DATASET_LINEAGE` | Dataset Artifact | Manifest hash changed upstream |

4. Name one **root cause** and quote the line that proves it. If no line proves
   it, write the operator command that gets the missing evidence.
5. Put the fix where the cause lives. HCL causes get an HCL fix through the
   Author steps. Every other cause gets an operator command or a named owner:
   training code, Dockerfile, Hydra config, or Dataset Artifact publication.
   A red preflight check stays red until its cause is fixed.

Done when: one root cause is quoted with its evidence, and its fix has a
location (`file:line` or an operator command).
