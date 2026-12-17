# Acquisition configuration

## Purpose

Acquisition configuration starts the Data workflow for one data source. It
names each published source file with a pinned MD5, the converter that writes
the canonical Dataset layout, the source license, and the workspace.

## Selection

Run the general entrypoint with the source's config name:

```bash
uv run python feral-vision/scripts/acquire.py \
    --config-name acquisition/atrw_reid_train acquisition.dry_run=false
```

`acquisition.dry_run=true` prints the plan and fetches nothing. Override
`acquisition.workspace=` for another destination, such as `/workspace` in a
Cloud Job. A Run Recipe never composes this group: input acquisition is not a
Run Recipe responsibility.

## Adding a source

1. Copy `atrw_reid_train.yaml` and give each file in `sources` a `uri` and
   `md5`. A URI may be `gs://bucket/object`, `https://...`, `file://...` or a
   local path.
2. Archives are unpacked by content: tar in any compression, zip, or a
   single-file `.gz`. Any other file is kept as is. Members that would leave
   their folder are rejected.
3. Choose a `converter`: a partial Hydra target called as
   `converter(unpacked_sources, payload)` that returns provenance counts.
   `sightkit_learn.data.acquisition.class_directories` turns an image source
   plus a CSV label list into `images/<class>/<file>`. Write a new converter
   only for a new label format.
4. Dry-run first, then run with `acquisition.dry_run=false`.

## Ownership

The entrypoint writes `<workspace>/payload/images/`,
`<workspace>/payload/annotations/`, and `<workspace>/dataset-input.json`, the
layout the Dataset Artifact publisher accepts. A complete workspace, marked by
its `dataset-input.json`, makes a run a no-op with no download; any other
existing workspace is refused rather than overwritten. The data-flow boundary
is defined in [the program flow](../../../docs/agents/program-flow.md).
