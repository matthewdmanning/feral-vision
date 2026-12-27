terraform {
  required_version = "~> 1.16"

  backend "gcs" {
    bucket = "YOUR_OPERATIONS_BUCKET"
    prefix = "terraform/runs/training_vm"
  }

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.0"
    }
  }
}
