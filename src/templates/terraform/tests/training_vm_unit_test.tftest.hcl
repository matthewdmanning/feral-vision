# Mocked-provider tests for terraform/runs/training_vm.
#
# These run against a mocked Google provider: they prove the configuration's
# own settings without reaching Google Cloud or needing credentials.
#
#   terraform -chdir=terraform/tests init
#   terraform -chdir=terraform/tests test

variable "test_gcs_uri_prefix" {
  description = "Cloud Storage URI prefix supplied through TF_VAR_test_gcs_uri_prefix."
  type        = string
}

mock_provider "google" {}

override_data {
  target = data.google_storage_bucket.dataset
  values = {
    name = "test-dataset-bucket"
  }
}

override_data {
  target = data.google_compute_network.training
  values = {
    self_link = "projects/test-project/global/networks/default"
  }
}

override_data {
  target = data.google_compute_image.trainer_boot
  values = {
    self_link = "https://www.googleapis.com/compute/v1/projects/deeplearning-platform-release/global/images/pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20260901"
  }
}

override_data {
  target = data.google_parameter_manager_parameter_version.run
  values = {
    parameter_data = yamlencode({
      run_config_name              = "runs/detection"
      training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
      dataset_artifact_prefix      = "datasets/coco/train2017/variant-a"
      source_annotation_generation = "1756000000000001"
    })
  }
}

variables {
  gcs_uri_prefix        = var.test_gcs_uri_prefix
  bucket_name           = "test-dataset-bucket"
  bucket_project_id     = "test-project"
  run_id                = "run-20260921-abc"
  run_parameter         = "fv-run-test"
  project_id            = "test-project"
  service_account_email = "trainer@test-project.iam.gserviceaccount.com"
  artifact_prefix       = "${var.gcs_uri_prefix}test-operations-bucket/runs"
}

run "single_gpu_trainer_shape_is_fixed" {
  command = plan
  module { source = "../runs/training_vm" }

  assert {
    condition     = output.trainer_instance_name == "feral-vision-trainer-run-20260921-abc"
    error_message = "Trainer instance name must derive from run_id."
  }

  assert {
    condition     = google_compute_instance.trainer.machine_type == "n1-standard-4"
    error_message = "The one-off trainer must use the reviewed n1-standard-4 shape."
  }

  assert {
    condition = (
      length(google_compute_instance.trainer.guest_accelerator) == 1 &&
      google_compute_instance.trainer.guest_accelerator[0].type == "nvidia-tesla-t4" &&
      google_compute_instance.trainer.guest_accelerator[0].count == 1
    )
    error_message = "The trainer must attach exactly one NVIDIA T4."
  }

  assert {
    condition = (
      length(google_compute_instance.trainer.scratch_disk) == 1 &&
      google_compute_instance.trainer.scratch_disk[0].interface == "NVME"
    )
    error_message = "The trainer must attach exactly one NVMe Local SSD."
  }

  assert {
    condition = (
      google_compute_instance.trainer.scheduling[0].provisioning_model == "STANDARD" &&
      google_compute_instance.trainer.scheduling[0].on_host_maintenance == "TERMINATE" &&
      google_compute_instance.trainer.scheduling[0].automatic_restart == false &&
      google_compute_instance.trainer.scheduling[0].instance_termination_action == "DELETE"
    )
    error_message = "The disposable GPU trainer must keep the reviewed on-demand lifecycle."
  }

  assert {
    condition     = length(google_compute_instance.trainer.network_interface[0].access_config) == 1
    error_message = "The trainer needs one ephemeral external address because this root does not manage Cloud NAT."
  }

  assert {
    condition = (
      length(google_compute_instance.trainer.service_account) == 1 &&
      contains(google_compute_instance.trainer.service_account[0].scopes, "cloud-platform")
    )
    error_message = "The trainer must use the existing service account with cloud-platform scope."
  }

  assert {
    condition     = google_compute_instance.trainer.boot_disk[0].initialize_params[0].image == "https://www.googleapis.com/compute/v1/projects/deeplearning-platform-release/global/images/pytorch-2-9-cu129-ubuntu-2204-nvidia-580-v20260901"
    error_message = "The plan must pin the concrete DLVM image resolved from the NVIDIA-580 family."
  }

  assert {
    condition     = !contains(keys(google_compute_instance.trainer.metadata), "install-nvidia-driver")
    error_message = "The NVIDIA-580 DLVM image already includes the driver; startup must not schedule a first-boot reinstall/reboot."
  }

  assert {
    condition     = output.run_artifact_uri == "${var.gcs_uri_prefix}test-operations-bucket/runs/detection/datasets/coco/train2017/variant-a/run-20260921-abc"
    error_message = "Run artifact URI must be scoped to the recipe, dataset prefix, and run_id."
  }

  assert {
    condition = (
      output.run_config_name == "runs/detection" &&
      strcontains(google_compute_instance.trainer.metadata_startup_script, "-e CONFIG_NAME=\"$run_config_name\"") &&
      strcontains(google_compute_instance.trainer.metadata_startup_script, "runs/detection")
    )
    error_message = "The startup script must pass the selected run_config_name into docker run."
  }

  assert {
    condition     = strcontains(google_compute_instance.trainer.metadata_startup_script, "dataset-artifact.json")
    error_message = "The startup script must preserve the Dataset Artifact manifest seam."
  }

  assert {
    condition = (
      !strcontains(lower(google_compute_instance.trainer.metadata_startup_script), "dvc init") &&
      !strcontains(lower(google_compute_instance.trainer.metadata_startup_script), "dvc repro") &&
      !strcontains(lower(google_compute_instance.trainer.metadata_startup_script), "dvc.lock")
    )
    error_message = "The GPU runtime must not re-version the published Dataset Artifact with DVC."
  }
}

run "dataset_uri_resolves_against_the_dataset_bucket" {
  command = plan
  module { source = "../runs/training_vm" }

  assert {
    condition     = output.dataset_artifact_uri == "${var.gcs_uri_prefix}test-dataset-bucket/datasets/coco/train2017/variant-a"
    error_message = "Dataset Artifact URI must resolve against the dataset-only bucket and the selected prefix."
  }
}

run "trainer_attaches_to_the_read_auto_mode_network" {
  command = plan
  module { source = "../runs/training_vm" }

  assert {
    condition     = output.trainer_network == "projects/test-project/global/networks/default"
    error_message = "The trainer must attach to the network read from the data source."
  }
}

run "rejects_run_id_that_would_overflow_vm_name" {
  command = plan
  module { source = "../runs/training_vm" }

  variables {
    run_id = "run-abcdefghijklmnopqrstuvwxyz0123456789x"
  }

  expect_failures = [var.run_id]
}

run "rejects_artifact_prefix_inside_the_dataset_bucket" {
  command = plan
  module { source = "../runs/training_vm" }

  variables {
    artifact_prefix = "${var.gcs_uri_prefix}test-dataset-bucket/runs/detection"
  }

  expect_failures = [var.artifact_prefix]
}

run "rejects_a_mutable_training_image_tag" {
  command = plan
  module { source = "../runs/training_vm" }

  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/detection"
        training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer:latest"
        dataset_artifact_prefix      = "datasets/coco/train2017/variant-a"
        source_annotation_generation = "1756000000000001"
      })
    }
  }

  expect_failures = [google_compute_instance.trainer]
}

run "rejects_a_bucket_qualified_dataset_prefix" {
  command = plan
  module { source = "../runs/training_vm" }

  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/detection"
      training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "test-dataset-bucket/datasets/coco/train2017/variant-a"
        source_annotation_generation = "1756000000000001"
      })
    }
  }

  expect_failures = [google_compute_instance.trainer]
}

run "accepts_a_dataset_prefix_named_after_its_data_config" {
  command = plan
  module { source = "../runs/training_vm" }

  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/detection"
      training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "data/coco_animals_augmented/v1"
        source_annotation_generation = "1756000000000001"
      })
    }
  }

  assert {
    condition     = output.dataset_artifact_uri == "${var.gcs_uri_prefix}test-dataset-bucket/data/coco_animals_augmented/v1"
    error_message = "A data/<data config name>/<version> prefix must select that Dataset Artifact."
  }
}

run "rejects_a_data_prefix_without_a_version" {
  command = plan
  module { source = "../runs/training_vm" }

  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/detection"
      training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "data/coco_animals_augmented"
        source_annotation_generation = "1756000000000001"
      })
    }
  }

  expect_failures = [google_compute_instance.trainer]
}

run "rejects_an_unpinned_annotation_generation" {
  command = plan
  module { source = "../runs/training_vm" }

  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/detection"
      training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "datasets/coco/train2017/variant-a"
        source_annotation_generation = "latest"
      })
    }
  }

  expect_failures = [google_compute_instance.trainer]
}

run "rejects_a_container_mount_that_does_not_match_the_host_mount" {
  command = plan
  module { source = "../runs/training_vm" }

  variables {
    dataset_host_mount_dir      = "/mnt/disks/ssd/dataset-artifact"
    dataset_container_mount_dir = "/data/somewhere-else"
  }

  expect_failures = [var.dataset_container_mount_dir]
}

run "rejects_plaintext_http_to_a_remote_mlflow_host" {
  command = plan
  module { source = "../runs/training_vm" }

  variables {
    mlflow_tracking_uri = "http://mlflow.example.com:5000"
  }

  expect_failures = [var.mlflow_tracking_uri]
}

run "rejects_a_non_service_account_email" {
  command = plan
  module { source = "../runs/training_vm" }

  variables {
    service_account_email = "someone@example.com"
  }

  expect_failures = [var.service_account_email]
}

run "rejects_a_run_duration_below_the_minimum" {
  command = plan
  module { source = "../runs/training_vm" }

  variables {
    max_run_duration_seconds = 599
  }

  expect_failures = [var.max_run_duration_seconds]
}

run "rejects_a_run_duration_above_the_maximum" {
  command = plan
  module { source = "../runs/training_vm" }

  variables {
    max_run_duration_seconds = 604801
  }

  expect_failures = [var.max_run_duration_seconds]
}

run "rejects_an_artifact_uri_without_a_bucket" {
  command = plan
  module { source = "../runs/training_vm" }
  variables { artifact_prefix = "${var.test_gcs_uri_prefix}/runs/detection" }
  expect_failures = [var.artifact_prefix]
}

run "rejects_a_trailing_dataset_slash" {
  command = plan
  module { source = "../runs/training_vm" }
  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/detection"
      training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "datasets/coco/variant/"
        source_annotation_generation = "1756000000000001"
      })
    }
  }
  expect_failures = [google_compute_instance.trainer]
}

run "rejects_an_ssd_mount_outside_mnt" {
  command = plan
  module { source = "../runs/training_vm" }
  variables {
    local_ssd_mount_dir         = "/srv/ssd"
    dataset_host_mount_dir      = "/srv/ssd/dataset"
    dataset_container_mount_dir = "/data/dataset"
  }
  expect_failures = [var.local_ssd_mount_dir]
}

run "rejects_a_dataset_at_the_ssd_root" {
  command = plan
  module { source = "../runs/training_vm" }
  variables {
    dataset_host_mount_dir      = "/mnt/disks/ssd"
    dataset_container_mount_dir = "/data"
  }
  expect_failures = [var.dataset_host_mount_dir]
}

run "custom_inputs_reach_the_vm_and_startup" {
  command = plan
  module { source = "../runs/training_vm" }
  variables {
    local_ssd_mount_dir         = "/mnt/custom-ssd"
    dataset_host_mount_dir      = "/mnt/custom-ssd/nested/dataset"
    dataset_container_mount_dir = "/data/nested/dataset"
    service_account_email       = "alternate@test-project.iam.gserviceaccount.com" # gitleaks:allow -- fictional mocked service account
    instance_tags               = ["custom-training"]
    mlflow_tracking_uri         = "https://tracking.example.invalid"
    max_run_duration_seconds    = 600
  }
  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/detection"
      training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "datasets/coco/train2017/variant-a"
        source_annotation_generation = 1756000000000999
      })
    }
  }
  assert {
    condition = (
      google_compute_instance.trainer.service_account[0].email == "alternate@test-project.iam.gserviceaccount.com" && # gitleaks:allow -- fictional mocked service account
      toset(google_compute_instance.trainer.tags) == toset(["custom-training"]) &&
      google_compute_instance.trainer.scheduling[0].max_run_duration[0].seconds == 600
    )
    error_message = "Caller identity, firewall tags, and minimum lifetime must reach the VM."
  }
  assert {
    condition = alltrue([
      for assignment in [
        "readonly local_ssd_mount_dir=\"/mnt/custom-ssd\"",
        "readonly dataset_host_mount_dir=\"/mnt/custom-ssd/nested/dataset\"",
        "readonly dataset_container_mount_dir=\"/data/nested/dataset\"",
        "readonly mlflow_tracking_uri=\"https://tracking.example.invalid\"",
        "readonly annotation_generation=\"1756000000000999\""
      ] : strcontains(google_compute_instance.trainer.metadata_startup_script, assignment)
    ])
    error_message = "The rendered startup assignments must retain custom mounts, tracking URI, and annotation generation."
  }
}

run "accepts_another_run_recipe" {
  command = plan
  module { source = "../runs/training_vm" }

  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "runs/atrw_reid"
        training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "data/atrw_reid/v1"
        source_annotation_generation = "1756000000000001"
      })
    }
  }

  assert {
    condition = (
      output.run_config_name == "runs/atrw_reid" &&
      strcontains(google_compute_instance.trainer.metadata_startup_script, "readonly run_config_name=\"runs/atrw_reid\"")
    )
    error_message = "Another Hydra Run Recipe must reach the startup script unchanged."
  }

  assert {
    condition     = output.run_artifact_uri == "${var.gcs_uri_prefix}test-operations-bucket/runs/atrw_reid/data/atrw_reid/v1/run-20260921-abc"
    error_message = "Run outputs must sit under the selected recipe's folder."
  }
}

run "rejects_an_invalid_run_config_name" {
  command = plan
  module { source = "../runs/training_vm" }

  override_data {
    target = data.google_parameter_manager_parameter_version.run
    values = {
      parameter_data = yamlencode({
        run_config_name              = "invalid-recipe"
        training_image               = "us-east4-docker.pkg.dev/test-project/feral-docker/trainer@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        dataset_artifact_prefix      = "data/coco_animals_augmented/v1"
        source_annotation_generation = "1756000000000001"
      })
    }
  }

  expect_failures = [google_compute_instance.trainer]
}

run "accepts_the_maximum_run_duration" {
  command = plan
  module { source = "../runs/training_vm" }
  variables { max_run_duration_seconds = 604800 }
  assert {
    condition     = google_compute_instance.trainer.scheduling[0].max_run_duration[0].seconds == 604800
    error_message = "The maximum supported lifetime must be accepted and passed to Compute Engine."
  }
}
