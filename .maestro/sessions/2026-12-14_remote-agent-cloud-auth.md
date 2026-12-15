# Session: remote-agent-cloud-auth
Date: 2026-12-14

## Commands Run
- /streamline → Audited google-cloud-engineer for outdated gcloud use. Report only. No edits.
- /capture → This file.
- Note: the /agent-workflow skill does not exist in the repo. Both commands ran without it.

## Decisions
- Core goal: get the project ID and settings that cloud jobs need. Local and remote (Claude Code cloud) agents must work with no human login per session.
- Remote agent credential: a session token. This is a short-lived access token (1 hour or less) for a limited service account, made from the signed-in local machine. The user decided this. Do not reopen it.
- Rejected: a service account key in a cloud environment variable. Any command in the session can read the variable. A prompt injection could upload the key to `*.googleapis.com` or push it to GitHub.
- Rejected: a network secret that holds the key. The proxy only adds a fixed header value. It cannot sign a JWT.
- Rejected: a token broker on Cloud Run. It must be public, it is guarded by one shared password, and a tricked session can still call it.
- Settings source: Parameter Manager, `render` with version `latest`. Project ID comes from the credential, not from a scan of all projects.

## Files Changed
- None in the repo.

## Open Issues
- The agent files still use `gcloud` where the Python SDK fits:
  - `.claude/agents/google-cloud-engineer/settings.md`: project scan, `gcloud auth print-access-token`, `gcloud projects list`.
  - `.claude/agents/google-cloud-engineer.md`: token step, `gcloud auth list` check, `curl` guardrail, "source flags from gcloud --help".
  - `.claude/agents/google-cloud-engineer/scripts.md`: `gcloud artifacts repositories list` and `gcloud artifacts packages list`.
- `find_project_id()` in `src/sightkit_learn/google_cloud.py` and `feral-vision/scripts/resolve_project_id.py` become legacy.
- Rendered parameters contain resolved secret values. The parameter principal reads Secret Manager, not the caller. Any account that can render the parameter sees every secret in it.
- Unverified: how a session token reaches a cloud session without manual paste.
- Unverified: whether a service account key's `project_id` is the project that holds the account.
- `settings.md:25` says only `render` accepts `latest`. Google added `latest` on 2026-04-07. Check this line.

## Next Steps
1. Wait for the user to request the session-token plan. Do not start it unasked.
2. Design how the local machine makes the token: `generateAccessToken` for the limited account, lifetime 3600 seconds or less.
3. Split the Parameter Manager parameter. Put job settings in one parameter and secrets in another. Grant the agent account `roles/parametermanager.parameterAccessor` on the job-settings parameter only.
4. Replace the project scan in `settings.md` and the `gcloud` steps in `google-cloud-engineer.md` and `scripts.md` with the SDK path.
5. Remove `find_project_id()` and `resolve_project_id.py` with their tests. Run `uv run python -m pytest`.
