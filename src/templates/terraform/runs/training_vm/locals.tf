locals {
  vm_name = "feral-vision-trainer-${var.run_id}"

  # The provider marks parameter_data sensitive. The raw version holds run
  # settings and unresolved __REF__ links only, never secret values.
  run_settings                 = nonsensitive(yamldecode(data.google_parameter_manager_parameter_version.run.parameter_data))
  training_image               = local.run_settings.training_image
  dataset_artifact_prefix      = local.run_settings.dataset_artifact_prefix
  source_annotation_generation = tostring(local.run_settings.source_annotation_generation)

  dataset_base_uri = "gs://${data.google_storage_bucket.dataset.name}/${local.dataset_artifact_prefix}"
  # The recipe and dataset folders keep runs of different recipes and datasets
  # apart. sightkit_learn.storage_layout.run_prefix defines the same layout.
  run_artifact_uri = "${trimsuffix(var.artifact_prefix, "/")}/${trimprefix(local.run_config_name, "runs/")}/${local.dataset_artifact_prefix}/${var.run_id}"

  labels = merge(var.labels, { run-id = var.run_id })

  machine_type    = "n1-standard-4"
  gpu_type        = "nvidia-tesla-t4"
  run_config_name = local.run_settings.run_config_name
}
