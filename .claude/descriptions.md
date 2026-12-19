# Descriptions Log

## `_load_adapters` — mcp/server/main.py

Use this function to discover all registered source adapters by scanning SOURCES_DIR.

## `_scan_source_keys` — mcp/server/main.py

Use this function to read each adapter's SOURCE_KEY without importing provider libraries.

## `SourceAdapter.default_location` — src/sightkit_learn/models/sources/SourceAdapter.py

Use this function to choose architecture.location when inspection names none.

## `HFAdapter.default_location` — src/sightkit_learn/models/sources/HFAdapter.py

Use this function to point architecture.location at the model's Hub page.

## `UltralyticsAdapter.default_location` — src/sightkit_learn/models/sources/UltralyticsAdapter.py

Use this function to pick the Ultralytics constructor from the model filename.

## `_matches` — mcp/server/main.py

Use this function to match a filter against a candidate field that may hold a list.

## `_architecture_task` — src/sightkit_learn/models/sources/UltralyticsAdapter.py

Use this function to find a catalogue entry's architecture YAML and the task it declares.

## `_vision_task` — src/sightkit_learn/models/sources/TorchHubAdapter.py

Use this function to read an entrypoint's project task from installed TorchVision model groups.

## `_register_call` — mcp/server/main.py

Use this function to read the name and cv_task from an ``@register("name", task=...)`` decorator node.

## `_local_models` — mcp/server/main.py

Use this function to find in-repository nn.Module models marked with ``@register`` without importing them.

## `_close_names` — mcp/server/main.py

Use this function to rank saved registry names that nearly match a requested name.

## `_resolve_adapter` — mcp/server/main.py

Use this function to load and instantiate the SourceAdapter subclass for a given source key.

## `_build_cfg` — mcp/server/main.py

Use this function to construct an OmegaConf DictConfig in the shape expected by SourceAdapter.inspect().

## `inspect_model` — mcp/server/main.py

Use this function to inspect a model via its source adapter and return metadata as JSON.

## `list_adapters` — mcp/server/main.py

Use this function to list all source adapters currently registered in sources/.

## `main` — scripts/register_model.py

Use this function to run the register-model CLI, which inspects a model and writes the result to model_registry.json.

## `load_image` — src/feral_segmentor/io_utils.py

Use this function to load an image from disk as an unchanged NumPy array (BGR, any depth).

## `save_image` — src/feral_segmentor/io_utils.py

Use this function to write a NumPy image array to disk.

## `read_json` — src/feral_segmentor/io_utils.py

Use this function to load a JSON file and return its contents as a Python object.

## `write_json` — src/feral_segmentor/io_utils.py

Use this function to serialise a Python object to a pretty-printed JSON file.

## `_build_index` — src/feral_segmentor/io_utils.py

Use this function to scan a dataset root and pair each image with its annotation file(s).

## `_read_image_tensor` — src/feral_segmentor/io_utils.py

Use this function to load an image as a (C, H, W) uint8 tensor for use in PyTorch datasets.

## `_load_annotation` — src/feral_segmentor/io_utils.py

Use this function to load an annotation file, dispatching to the correct type by extension.

## `DatasetSource` — src/feral_segmentor/io_utils.py

Represents a scanned dataset root that loads image / annotation pairs on demand; inject into AnnotationDataset or StreamingAnnotationDataset to supply all file I/O.

## `AnnotationDataset` — src/feral_segmentor/data/dataset.py

Represents a map-style PyTorch dataset over image / annotation pairs; owns the Dataset protocol and optional transforms, delegates all I/O to an injected DatasetSource.

## `StreamingAnnotationDataset` — src/feral_segmentor/data/dataset.py

Represents a streaming PyTorch iterable dataset over image / annotation pairs with automatic worker partitioning; delegates all I/O to an injected DatasetSource.

## `Annotation` — src/feral_segmentor/data/annotations.py

Base class for all task-specific annotation types; subclasses hold task data and implement load() to materialise lazy references from disk.

## `MaskAnnotation` — src/feral_segmentor/data/annotations.py

Represents a pixel-level semantic segmentation mask loaded lazily from an image file on disk.

## `BBoxAnnotation` — src/feral_segmentor/data/annotations.py

Represents YOLO-format bounding box instance annotations loaded lazily from a .txt file on disk.

## `ClassificationAnnotation` — src/feral_segmentor/data/annotations.py

Represents a single classification head annotation already resident in memory; no disk I/O required.

## `DetectionAnnotation` — src/feral_segmentor/data/annotations.py

Represents a binary present/absent detection annotation already resident in memory; no disk I/O required.

## `PoseAnnotation` — src/feral_segmentor/data/annotations.py

Represents a keypoint pose annotation stub; load() is not yet implemented.

## `_storage_uri_prefix` — tests/test_dataset_artifact.py
Use this fixture to isolate publication from operator URI configuration.

## `_exercise_server` — tests/test_model_inspector_mcp.py
Use this function to verify adapter tools through the real stdio server.

## `test_model_inspector_serves_adapter_tools_over_stdio` — tests/test_model_inspector_mcp.py
Use this function to catch server startup and tool protocol regressions.

## `dvc_repo` — tests/test_dvc_registration.py
Use this function when registration needs a real repository and local remote.

## `test_register_restores_selected_dataset_without_tracking_other_data` — tests/test_dvc_registration.py
Use this function to verify Dataset selection, durable upload, and recovery.

## `test_register_rejects_invalid_dataset_before_recording_metadata` — tests/test_dvc_registration.py
Use this function to prevent accidental registration of an invalid folder.

## `_startup_checks` — feral-vision/terraform/preflight/preflight.py and src/templates/terraform/preflight/preflight.py
Use this function to reject startup syntax and path errors before VM creation.

## `instance_output_uri` — feral-vision/scripts/runs/run_outputs.py
Use this function to isolate one attempt under its numeric VM instance ID.

## `upload_file` — feral-vision/scripts/runs/run_outputs.py
Use this function to upload a stable snapshot and verify its cloud bytes.

## `publish_outputs` — feral-vision/scripts/runs/run_outputs.py
Use this function to preserve every output, including live SQLite databases.

## `watch_outputs` — feral-vision/scripts/runs/run_outputs.py
Use this function to retain periodic copies before an unexpected VM loss.

## `train` — feral-vision/scripts/runs/run_outputs.py
Use this function to run the selected Hydra config without losing local outputs.

## `export_mlflow_run` — feral-vision/scripts/runs/run_outputs.py
Use this function to retain the run's tracking records and native model files.

## `finish_outputs` — feral-vision/scripts/runs/run_outputs.py
Use this function to publish terminal status only after all outputs verify.

## `cloud` — tests/test_cloud_run_outputs.py
Use this fixture for SDK-signature-checked uploads with retained remote bytes.

## `test_export_restores_arbitrary_files_logs_and_live_sqlite` — tests/test_cloud_run_outputs.py
Use this test to prove exports survive deletion of the source workspace.

## `test_failed_export_never_publishes_terminal_status` — tests/test_cloud_run_outputs.py
Use this test to reject success when any required output cannot upload.

## `test_failed_training_exports_its_diagnostics_and_failure_status` — tests/test_cloud_run_outputs.py
Use this test to retain partial outputs when training itself failed.

## `test_each_attempt_is_scoped_to_numeric_vm_identity` — tests/test_cloud_run_outputs.py
Use this test to prevent shared output locations across VM attempts.

## `test_remote_checksum_mismatch_is_an_export_failure` — tests/test_cloud_run_outputs.py
Use this test to require cloud verification rather than upload success alone.

## `test_shell_captures_both_streams_and_exports_after_training` — tests/test_cloud_run_outputs.py
Use this test to exercise the real shell and exporter across child processes.

## `test_real_hydra_training_and_mlflow_outputs_restore_after_workspace_loss` — tests/test_cloud_run_outputs.py
Use this test to recover real 2D training outputs without the original workspace.

## `test_failed_checkpoint_save_preserves_previous_weights` — tests/test_cloud_run_outputs.py
Use this test to protect the last complete checkpoint against a failed save.

## `blob_for` — tests/test_cloud_run_outputs.py
Use this function to model GCS generation checks and read-back metadata.

## `reload` — tests/test_cloud_run_outputs.py
Use this function to expose metadata only for existing objects.

## `upload` — tests/test_cloud_run_outputs.py
Use this function to retain uploaded bytes rather than merely count calls.


## `instance_output_uri` — src/templates/scripts/runs/run_outputs.py
Use this function to isolate one attempt under its numeric VM instance ID.

## `upload_file` — src/templates/scripts/runs/run_outputs.py
Use this function to upload a stable snapshot and verify its cloud bytes.

## `publish_outputs` — src/templates/scripts/runs/run_outputs.py
Use this function to preserve every output, including live SQLite databases.

## `watch_outputs` — src/templates/scripts/runs/run_outputs.py
Use this function to retain periodic copies before an unexpected VM loss.

## `train` — src/templates/scripts/runs/run_outputs.py
Use this function to run the selected Hydra config without losing local outputs.

## `export_mlflow_run` — src/templates/scripts/runs/run_outputs.py
Use this function to retain the run's tracking records and native model files.

## `finish_outputs` — src/templates/scripts/runs/run_outputs.py
Use this function to publish terminal status only after all outputs verify.

## `finish` — feral-vision/scripts/runs/cloud_train.sh
Use this function to drain logs and verify exports before returning the training status.

## `interrupt` — feral-vision/scripts/runs/cloud_train.sh
Use this function to stop training descendants before preserving interrupted outputs.

## `finish` — src/templates/scripts/runs/cloud_train.sh
Use this function to drain logs and verify exports before returning the training status.

## `interrupt` — src/templates/scripts/runs/cloud_train.sh
Use this function to stop training descendants before preserving interrupted outputs.

## `test_periodic_export_updates_cloud_logs_and_recovers_from_upload_failure` — tests/test_cloud_run_outputs.py
Use this test to verify successive exports without waiting for real timers.

## `interrupted_save` — tests/test_cloud_run_outputs.py
Use this function to reproduce a disk-full failure after partial writes.

## `next_interval` — tests/test_cloud_run_outputs.py
Use this function to advance log contents between export intervals.

## `model_definition` — src/sightkit_learn/models/offline_registry.py
Use this function to validate gathered information before saving a prep definition.

## `save_model_definition` — src/sightkit_learn/models/offline_registry.py
Use this function to preserve a validated prep definition in the offline JSON registry.

## `load_model_definition` — src/sightkit_learn/models/offline_registry.py
Use this function to recover prep information and its Hydra configuration without a provider call.

## `save_model` — mcp/server/main.py
Use this function to save an inspected model in models/registry/model_registry.json.

## `get_model` — mcp/server/main.py
Use this function to retrieve offline model information and Hydra YAML without provider access.

## `_inspect_loaded` — src/sightkit_learn/models/sources/SourceAdapter.py
Use this function to recover explicit model attributes and recognizable classifier outputs.

## `_exercise_prep` — tests/test_model_inspector_mcp.py
Use this function to exercise real adapters, registry files and Hydra through MCP stdio.

## `test_model_inspector_gathers_and_saves_all_providers_offline` — tests/test_model_inspector_mcp.py
Use this function to verify prep ends with provider metadata and usable Hydra config.

## `test_offline_registry_preserves_saved_data_when_replacement_fails` — tests/test_model_inspector_mcp.py
Use this function to verify a failed write cannot truncate gathered model information.

## `test_offline_registry_reads_existing_model_metadata` — tests/test_model_inspector_mcp.py
Use this function to keep existing prep entries readable without losing provider metadata.

## `test_hf_inspection_reads_class_information_without_fetching_weights` — tests/test_source_adapters.py
Use this function to verify Hub config and weight choices remain provider facts.

## `list_models` — mcp/server/main.py
Use this function to discover models from a registered provider before inspecting them.

## `SourceAdapter.list_models` — src/sightkit_learn/models/sources/SourceAdapter.py
Use this function to discover provider model identifiers and inspection locations.

## `HFAdapter.list_models` — src/sightkit_learn/models/sources/HFAdapter.py
Use this function to discover Hugging Face repositories without downloading model weights.

## `TorchHubAdapter.list_models` — src/sightkit_learn/models/sources/TorchHubAdapter.py
Use this function to discover entrypoints in an explicitly supplied Torch Hub repository.

## `UltralyticsAdapter.list_models` — src/sightkit_learn/models/sources/UltralyticsAdapter.py
Use this function to enumerate installed Ultralytics architectures and known pretrained checkpoints.

## `_model_class` — src/sightkit_learn/models/sources/UltralyticsAdapter.py
Use this function to select the native Ultralytics constructor for a catalogue entry.

## `test_hf_discovery_uses_provider_search_and_task_filters` — tests/test_source_adapters.py
Use this function to verify Hub discovery returns identifiers suitable for inspection.

## `test_torch_hub_discovery_returns_repository_entrypoints` — tests/test_source_adapters.py
Use this function to verify Torch Hub discovery keeps repositories and model entrypoints distinct.

## `test_ultralytics_discovery_includes_architectures_and_checkpoint_families` — tests/test_source_adapters.py
Use this function to verify the installed catalogue exposes more than a single YOLO checkpoint.

## `test_ultralytics_inspection_uses_catalogue_constructor` — tests/test_source_adapters.py
Use this function to verify discovered non-YOLO models can be inspected through their native constructors.

## `test_ultralytics_architecture_inspection_reports_weight_options_without_inventing_labels` — tests/test_source_adapters.py
Use this function to distinguish architecture defaults from pretrained class vocabulary.

## `_prepare_repository` — src/sightkit_learn/models/sources/TorchHubAdapter.py
Use this function to retain installed TorchVision extensions when Hub adds its source checkout to sys.path.

## `test_torch_hub_inspection_reports_torchvision_weight_options` — tests/test_source_adapters.py
Use this function to verify available TorchVision weights and labels are gathered without choosing starting weights.

## `_hub_metadata` — src/sightkit_learn/models/sources/TorchHubAdapter.py
Use this function to read published Hub entrypoint declarations without executing repository code.

## `hub_metadata_transport` — tests/test_source_adapters.py
Use this fixture to expose Hub declarations while making execution of the source fail.

## `test_ultralytics_adapter_fetch_returns_native_module` — tests/test_source_adapters.py
Use this function to verify training acquisition still returns the native module.

## `test_ultralytics_inspection_reads_metadata_without_constructing_models` — tests/test_source_adapters.py
Use this function to gather native constructor documentation without constructing a model.

## `test_ultralytics_constructors_exist_in_installed_package` — tests/test_source_adapters.py

Use this function to catch an Ultralytics upgrade that renames or drops a constructor.

## `test_register_rejects_unknown_tasks` — tests/test_model_inspector_mcp.py

Use this function to verify a custom model's declared cv_task fails early when invalid.

## `test_models_registered_before_the_cv_task_rename_stay_readable` — tests/test_model_registry.py

Use this function to keep MLflow models and journal entries saved as model_outputs readable.

## `test_register_tasks_match_every_source` — tests/test_model_inspector_mcp.py

Use this function to verify custom models and providers share one cv_task value set.

## `_has_keypoints` — src/sightkit_learn/models/sources/TorchHubAdapter.py

Use this function to check TorchVision weight metadata for keypoint names without loading weights.

## `test_torchvision_tasks_follow_groups_and_keypoint_weights` — tests/test_source_adapters.py

Use this function to verify TorchVision models with keypoint weights are pose models.

## `meta_build` — src/sightkit_learn/models/architecture.py

Use this function to construct a model on the meta device, with layers but no weight data.

## `_known_head` — src/sightkit_learn/models/architecture.py

Use this function to read category and keypoint counts from heads TorchVision models are known to have.

## `module_details` — src/sightkit_learn/models/architecture.py

Use this function to read architecture facts from a built model's layers.

## `torchvision_weight_details` — src/sightkit_learn/models/architecture.py

Use this function to read category, keypoint and input-size facts from a TorchVision weights enum.

## `_config_details` — src/sightkit_learn/models/sources/HFAdapter.py

Use this function to read architecture facts from a Hub config.json and a meta-device build of its class.

## `_vision_details` — src/sightkit_learn/models/sources/TorchHubAdapter.py

Use this function to read architecture facts from a meta-device build of an installed TorchVision model and its weights metadata.

## `write_model_config` — src/sightkit_learn/models/offline_registry.py

Use this function to store a validated model definition as a Hydra model config YAML.

## `_local_details` — mcp/server/main.py

Use this function to read architecture facts by building a repository model on the meta device.

## `output_size` — src/sightkit_learn/models/output_size.py

Use this function to read a config's training head sizes, including legacy num_classes, as one map.

## `require_supported` — src/sightkit_learn/models/output_size.py

Use this function to stop a source from silently ignoring an output size it cannot apply.

## `test_legacy_num_classes_still_sizes_classes` — tests/test_source_adapters.py

Use this function to verify configs written before output_size still set the class head.

## `test_ultralytics_pose_resizes_keypoints_and_keeps_values_per_keypoint` — tests/test_source_adapters.py

Use this function to verify a keypoint resize keeps the values stored for each keypoint.

## `test_sources_reject_output_sizes_they_cannot_apply` — tests/test_source_adapters.py

Use this function to verify each source names the output sizes it supports when given others.
