# Cloud / Infrastructure Requirements

| ID | Requirement |
|----|-------------|
| I-01 | Training shall run in a Docker container on a GCE GPU instance. |
| I-02 | Base image: `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04`. |
| I-03 | Container image shall be stored in Google Artifact Registry. |
| I-04 | GCS authentication shall use Workload Identity (instance service account) — no key files. |
| I-05 | Dataset shall be synced from GCS to an attached SSD (`/data/`) before training starts. |
| I-06 | Training outputs shall be pushed to GCS on completion. |
| I-07 | MLflow tracking server shall run as a sidecar process on the same instance, with artifacts stored in GCS. |
| I-08 | All GCS bucket names, project IDs, and instance configuration shall remain outside the Docker image (supplied via environment variables or Parameter Manager at runtime). |
