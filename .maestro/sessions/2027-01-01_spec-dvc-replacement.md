# Session: spec for DVC replacement
Date: 2027-01-01

## Commands Run
- /decision-rule → resolved the raw data checksum location (MLflow `datasets` table)
- /capture → this file

## Decisions
The spec records every decision: `streamlined-spec.md`. This file does not restate them.

## Files Changed
- `streamlined-spec.md`: rewritten from the agent-written draft to the settled spec. Untracked.
- `docs/domain/glossary.md`: MLflow-based terms added or rewritten; Run Record and Model Artifact removed.
- GitHub issue #153 created: document deterministic training in framework docs.

## Open Issues
- Open decisions are listed in the handoff below.
- Spec items marked **Proposed** are not confirmed.
- The migration GitHub issues are not yet created. One is already named in the spec: the Hydra tracking section.
- The rest of the docs are stale, because of this new spec.

## Next Steps
1. Settle the two decisions in the handoff.
2. Confirm or reject the spec items marked **Proposed**.
3. Create the migration GitHub issues from the spec.

## Handoff (last response, verbatim)

I've updated the spec and the glossary with your answers. Nothing is committed.

- **Spec:** `C:\GitHub\feral-vision\streamlined-spec.md`
- **Glossary:** `C:\GitHub\feral-vision\docs\domain\glossary.md`

### Answers to your questions

- **4. "Version ID":** object stores can keep numbered versions of each object. On GCS that number is the object's "generation". I meant to pin the exact bytes of each file in case an object was overwritten. The original data source is immutable, so this added nothing. I removed it along with item 7.
- **6. "Digest":** MLflow's name for the dataset hash field, a `VARCHAR(36)` column. MLflow computes its own digests as an MD5 hex string cut to 8 characters (`get_normalized_md5_digest`).
  - I dropped my truncation design.
  - The spec now proposes BLAKE2b at a 16-byte digest size. It outputs 32 hex characters directly, so nothing is cut.
- **8. How I built it:** I assumed the modifications sit under `data` keys in the config. That was a guess about the layout. The spec now says only that the modification config is part of the resolved Hydra config.
- **17. Hydra config code:**
  - `config/schema.py` uses dataclasses, which `config/store.py` registers in Hydra's ConfigStore.
  - Each YAML file merges onto a typed node. That checks types and rejects unknown keys.
  - Each variant, such as an optimizer, has its own schema in a config group.
  - The spec keeps this and drops Pydantic.
- **23. Discriminated unions:** a Pydantic feature (`Field(discriminator=...)`). Hydra's docs say structured configs support `Union` types only partially. Config groups already cover the same need, so I removed the term.
- **`stage_count`:** it came from the other agent's spec, where it meant the number of stages in a run's data processing sequence. You never used "stage". I left the tag out.

### Glossary changes

- **Added:** Run, Run metadata, Metrics, Database entry, Artifact (MLflow's definition), Original data source, Modification.
- **Rewritten:** Experiment, Dataset Variant, Registered Model, Model Version.
- **Removed:** Run Record and Model Artifact. Every reference to them now points to the new terms.
- **Left alone:** the DVC entries. Their cleanup belongs to the migration issues.

### Flags

- **Modification and Albumentations:** the Modification entry no longer says Albumentations is the only library that changes data. Conversion uses a different library, and you want conversion included.
- **Rerun override removed:** the original spec's rerun override contradicted your "never repeat a run" rule. I removed it, along with my proposed item 6.

### Decisions

1. Approve BLAKE2b at a 16-byte digest size for the Dataset Variant digest, or name another hash.
2. Confirm that `stage_count` stays out of the run tags.
