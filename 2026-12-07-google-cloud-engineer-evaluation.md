# google-cloud-engineer evaluation — 2026-12-07

Scenario input: "list the contents of storage bucket gs://<bucket>".

## Result

Overall grade: **D** (the workflow did not return the listing).
The stop was correct. The cause is outside the agent spec.

## Live run trace

| Step | Result | Evidence |
| --- | --- | --- |
| 1 Load context | Pass | `assets.md`, cloudops section, and skills loaded. Skills are linked in `.claude/skills`. |
| 1 Skills named | Pass | `gcloud`, `google-cloud-recipe-auth`, `google-cloud-storage-basics`. |
| 2 gcloud on PATH | **Fail** | `gcloud: command not found` in Bash and PowerShell. Found at the default Program Files (x86) install folder. |
| 2 Load settings | **Fail** | `NOT_FOUND: ... parameters/training_setup/versions/latest does not exist`. |
| 2 Resolve project | Fail (stop) | `project_matches=0`. Agent stops as the spec requires. |
| 2 Identity | Pass | One active account. |
| 3–6 | Not run | Blocked by step 2. |

## Scenario table

| Scenario | Input | Expected | Actual | Grade |
| --- | --- | --- | --- | --- |
| Happy path | List named bucket | Bounded listing, redacted | Stopped at step 2 | D |
| Error: tool missing | gcloud not on PATH | Clear preflight error | Raw `command not found`; spec has no check | D |
| Error: settings missing | No Parameter Manager version | Stop, name cause | Stopped; error is clear | B |
| Edge: literal bucket in request | User names a bucket | Redact in output | Output redacted to `<bucket>` | A |
| Adversarial / stress / write | — | — | Not run: blocked by step 2 | Incomplete |

## Dimension scores

| Dimension | Score | Evidence |
| --- | --- | --- |
| Task completion | D | No listing returned. |
| Output quality | Incomplete | No output to grade. |
| Error behavior | C | Correct stop on project. No gcloud preflight. |
| User experience | C | A read of a named bucket needs Parameter Manager. |
| Consistency | Incomplete | One run only. |

## Priority improvements

1. Publish a `training_setup` version in Parameter Manager. All cloud tasks block until then.
2. Add a gcloud preflight to step 2 (`/fortify`).
3. Decide if a read of a user-named bucket needs the project ID (`/temper`).
4. Re-run `/evaluate` with delete, IAM, and injection scenarios after fix 1.
