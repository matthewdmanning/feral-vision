# Session: cloud-session-gcp-auth
Date: 2026-12-15

## Commands Run
- No Maestro commands before capture. The /agent-workflow skill does not exist in the repo. Capture ran without it.
- /goal "fix the gaps by searching the docs, trial and error, or reasoning" → docs closed most gaps. The user's live setup closed the rest.
- /capture → This file. User result: the method succeeded.

## Decisions
- Cloud session credential: a network secret of type "GCP access token (with Service Account Key)". The proxy trades the key for access tokens outside the VM. The session never sees the key. This replaces decision 4 of 2026-12-14 (session token of 1 hour or less).
  - Rejected: a Bearer secret with a 12-hour token. The user can upload a secret at most once a month.
  - Rejected: a token broker on Cloud Run. The proxy type makes it unnecessary.
- Secret form values: key = JSON key of `claude-cloud-agent`; Scopes empty (gives `cloud-platform`); Subject empty; Allowed websites `*.googleapis.com`.
- Service account `claude-cloud-agent`, read-only roles: `storage.objectViewer`, `artifactregistry.reader`, `compute.viewer`, `logging.viewer`.
- Key creation block (`iam.disableServiceAccountKeyCreation`): lift for the project, make the key, then delete the project override. An existing key keeps working while the block applies.
- Session client settings:
  - Python: `AnonymousCredentials()`, so the client sends no `Authorization` header. Pass the project ID explicitly.
  - gcloud: `CLOUDSDK_AUTH_DISABLE_CREDENTIALS=true`, a setting that Google documents for an auth-adding proxy.
  - Project ID: `GOOGLE_CLOUD_PROJECT` and `CLOUDSDK_CORE_PROJECT` as cloud environment variables.
- Local setup snippets get the project ID from `feral-vision/scripts/resolve_project_id.py --export`. They never read `.env.local` directly.
- No retry loops of gcloud calls. Wait for an org policy change instead: Google documents up to 15 minutes.

## Files Changed
- `~/.claude/CLAUDE.md` (outside the repo): a Response Style rule. Fill every command value from the repo or the rules, and state an assumption only where a value cannot be filled. The rule does not reach cloud sessions. The user declined to copy it into the repo.
- No repo files changed.
- Cloud changes, made by the user: created service account `claude-cloud-agent`, lifted and restored the key block, created a key, and granted the four roles.

## Open Issues
- Docs do not state that the proxy renews Google tokens. The setup works, but no session has run longer than 1 hour yet.
- Docs do not state what the proxy does with a request that already has an `Authorization` header. The client settings above avoid that case.
- The user's `~/.claude/CLAUDE.md` rules do not load in cloud sessions.
- Agent files still use `gcloud` auth steps and the project scan (see the 2026-12-14 session). They must change to the proxy method.

## Next Steps
1. Confirm that the local key file `$HOME\fv-agent-key.json` is deleted.
2. In a cloud session longer than 70 minutes, run a Google Cloud read at the start and at the end, to confirm token renewal.
3. Update `.claude/agents/google-cloud-engineer.md`, `settings.md` and `scripts.md`: replace token steps and the project scan with `AnonymousCredentials` and `GOOGLE_CLOUD_PROJECT`.
4. Remove `find_project_id()` and `resolve_project_id.py` only if local setup no longer needs them. The setup snippets use the resolver now.
5. Rotate the key at most once a month: lift the block, make the new key, upload it, delete the old key, and restore the block.
