# COCO 2017 test upload to Cloud Storage

Status: planned, not run. No cloud reads or writes have succeeded yet.

## Goal

Test-run downloading 100 COCO 2017 `train` images and uploading them to the
Cloud Storage bucket and folder whose name is closest to "training data
images".

## Log of the 2026-12-13 attempt

1. The repository already has a bounded COCO acquisition path:
   [`pull_coco_train2017.py`](../../feral-vision/scripts/pull_coco_train2017.py)
   (FiftyOne, ten animal classes, `max_samples = max_epochs * batch_size`),
   wrapped by
   [`acquire_data_subset.sh`](../../feral-vision/scripts/cloud/acquire_data_subset.sh),
   which writes the canonical `payload/images/` and `payload/annotations/`
   layout.
2. The `google-cloud-engineer` agent applied `google-cloud-recipe-auth` and
   `google-cloud-storage-basics`, then stopped at authentication:
   - `gcloud` in the cloud session reads a placeholder
     `CLOUDSDK_AUTH_ACCESS_TOKEN`. Google returned `UNAUTHENTICATED`,
     `CREDENTIALS_MISSING`; `tokeninfo` returned `invalid_token`.
   - No Application Default Credentials file exists.
   - The session environment has no network secrets.
   - Project discovery reported zero projects, so no bucket was listed.
3. No computer folder was available for Remote Control.
4. The user declined the network-secret form and could not produce an access
   token.
5. Result: nothing downloaded, nothing uploaded, nothing to clean up.

## Blocker

A working Google identity with `storage.buckets.list`,
`storage.objects.list`, and `storage.objects.create` on the destination
bucket. Any one of these unblocks the run:

- **Google Cloud Shell (recommended).** It is already authenticated as the
  user, so it needs no token. Use the commands below.
- A Claude Code session attached through Remote Control to a computer with
  `gcloud auth login` and `gcloud auth application-default login` done.
- A network secret for `storage.googleapis.com` on the cloud environment.
  Access tokens expire after about one hour.

## Open decision: destination

Name matching is a fallback. The configured training data bucket is
`TRAINING_DATA_BUCKET_URI` (see [Cloud identity](../agents/cloudops.md#cloud-identity)),
so prefer it over the closest-named bucket.

That bucket is the dataset-only bucket. It is the source for Dataset Artifacts
under `datasets/<source>/<split>/<artifact>/payload/images/`, has Object
Retention Lock enabled, and has a 7-day soft-delete window
([Data and ingestion](../agents/data.md)). A raw test upload is not a Dataset
Artifact. Choose one before running:

1. **Scratch prefix (recommended for this test).** Upload to
   `<bucket>/scratch/coco2017-test-100/images/`. Plain `gcloud storage cp`
   sets no object retention, so the test objects stay deletable. Training must
   never read this prefix.
2. **Inside the closest existing images folder.** Use
   `<folder>/coco2017-test-100/`, as originally requested. Risk: it sits beside
   published payloads that training reads by exact prefix.
3. **Full publication path.** Run `acquire_data_subset.sh` with
   `MAX_EPOCHS=1` and `BATCH_SIZE=100`, then
   [`publish_dataset_artifact.sh`](../../feral-vision/scripts/cloud/publish_dataset_artifact.sh)
   with a new `DATASET_ARTIFACT_PREFIX`. This tests the real pipeline, but each
   object gets Unlocked retention (default 365 days), so it cannot be deleted
   early.

## Workflow

Run in Google Cloud Shell (`https://shell.cloud.google.com`).

### 1. Discover buckets and folders (read-only)

```bash
for b in $(gcloud storage buckets list --format="value(name)"); do echo "== gs://$b"; gcloud storage ls "gs://$b/"; gcloud storage ls "gs://$b/*/" 2>/dev/null; done
```

Pick the destination from the output and the decision above. Set it once in
the shell; every later step reads it. Replace `BUCKET_NAME`, and change the
prefix if you chose option 2:

```bash
BUCKET=BUCKET_NAME
PREFIX=scratch/coco2017-test-100/images
DEST="gs://$BUCKET/$PREFIX"
```

### 2. Check the destination is empty

```bash
gcloud storage ls "$DEST/" 2>/dev/null | wc -l
```

Expect `0`. If not, choose a new prefix; do not overwrite.

### 3. Download 100 COCO 2017 train images

This selects images containing the same ten animal classes as
`pull_coco_train2017.py`, without installing FiftyOne. The annotation archive
is about 250 MB.

```bash
WORK="$(mktemp -d)" && cd "$WORK" && curl -fsSLO http://images.cocodataset.org/annotations/annotations_trainval2017.zip && unzip -q annotations_trainval2017.zip annotations/instances_train2017.json && python3 -I - <<'PY'
import json
classes = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
data = json.load(open("annotations/instances_train2017.json"))
ids = {c["id"] for c in data["categories"] if c["name"] in classes}
keep = sorted({a["image_id"] for a in data["annotations"] if a["category_id"] in ids})[:100]
names = {i["id"]: i["file_name"] for i in data["images"]}
open("files.txt", "w").write("".join(f"{names[i]}\n" for i in keep))
PY
mkdir images && sed 's#^#http://images.cocodataset.org/train2017/#' files.txt | xargs -n 10 -P 4 curl -fsS --remote-name-all --output-dir images && ls images | wc -l
```

Expect `100`.

### 4. Upload without overwriting

```bash
gcloud storage cp --no-clobber "$WORK"/images/*.jpg "$DEST/"
```

### 5. Verify

```bash
gcloud storage ls "$DEST/" | wc -l && gcloud storage du -s "$DEST/"
```

Expect 100 objects. Compare the size with `du -sb "$WORK/images"`.

### 6. Clean up

Delete the local working copy:

```bash
rm -rf "$WORK"
```

To remove the test objects later (soft delete keeps them 7 days):

```bash
gcloud storage rm "$DEST/**"
```

## Done when

- The destination and its reason are recorded here.
- Step 5 shows 100 objects and a matching total size.
- The open decision above is resolved and recorded.
