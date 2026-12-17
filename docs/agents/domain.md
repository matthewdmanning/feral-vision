# Domain Docs

This is a single-context repository.

## Before exploring

Read these when they exist:

- `docs/domain/glossary.md`.
- `docs/domain/modules.md`, for the module layout and the production workflows.
- `docs/agents/bucket-layout.md`, for every Cloud Storage folder.
- Relevant ADRs under `docs/adr/`.

Their absence is normal. Proceed silently; domain-modeling skills create them lazily when terminology or decisions are resolved.

## Layout

```
docs/
|-- domain/
|   |-- glossary.md
|   `-- modules.md
`-- adr/
```

Use the glossary's canonical vocabulary in issues, designs, tests, and implementation. Surface any conflict with an existing ADR explicitly.
