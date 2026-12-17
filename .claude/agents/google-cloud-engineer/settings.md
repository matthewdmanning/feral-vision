# Discover the shared settings

The shared settings live in Parameter Manager. Parameter names, key names,
versions, locations, and the project change over time. Discover them each
session. Do not assume any of them.

## Rule

The target project is the one project whose newest enabled parameter versions
contain its own project display name. Zero or several such projects: report
the counts and stop.

## Endpoints

Source: Parameter Manager REST reference, `parametermanager.googleapis.com/v1`.

| Purpose | Request |
| --- | --- |
| Locations | `GET /v1/projects/{project}/locations` |
| Parameters | `GET /v1/{location}/parameters` |
| Versions | `GET /v1/{parameter}/versions` |
| Raw payload (secret references stay unresolved) | `GET /v1/{version}?view=FULL` |
| Values with secrets resolved | `GET /v1/{parameter}/versions/latest:render` |

- `GET` on a version does not accept `latest`. Only `render` does.
- A project with the API disabled returns `SERVICE_DISABLED`. Skip it.
- User credentials need a quota project. The script passes
  `quota_project_id`, which sets the `x-goog-user-project` header.

## Discovery script

Set `scratch` to the session scratchpad. One Python process makes every
request through `sightkit_learn.google_cloud`, which picks up the session's
credentials. It prints counts and parameter paths only. It writes `PROJECT_ID`
and `SETTINGS_VERSIONS` to `$scratch/cloud.env`.

```bash
umask 077
uv run --frozen python -I - "$scratch" <<'PY'
import base64, pathlib, shlex, sys

from googleapiclient.errors import HttpError

from sightkit_learn.google_cloud import create_service, execute, list_items

scratch = pathlib.Path(sys.argv[1])
manager = create_service("cloudresourcemanager", "v3").projects()
projects = {
    project["projectId"]: project.get("displayName", "")
    for project in list_items(manager, "search", "projects", pageSize=50)
}


def list_or_none(collection, field, **params):
    try:
        return list_items(collection, "list", field, pageSize=100, **params)
    except HttpError:
        return None  # API disabled or no access


matches = []
for project_id, display_name in projects.items():
    service = create_service("parametermanager", "v1", quota_project_id=project_id)
    locations = service.projects().locations()
    found = list_or_none(locations, "locations", name=f"projects/{project_id}")
    for location in found or []:
        parameters = locations.parameters()
        for parameter in list_or_none(parameters, "parameters", parent=location["name"]) or []:
            versions = list_or_none(parameters.versions(), "parameterVersions", parent=parameter["name"]) or []
            enabled = [v for v in versions if not v.get("disabled")]
            if not enabled:
                continue
            newest = max(enabled, key=lambda v: v["createTime"])
            body = execute(parameters.versions().get(name=newest["name"], view="FULL"))
            text = base64.b64decode(body.get("payload", {}).get("data", "")).decode(errors="replace")
            if display_name and display_name in text:
                matches.append((project_id, newest["name"]))

print(f"parameter versions that name their own project: {len(matches)}")
if len({project for project, _ in matches}) != 1:
    sys.exit("Settings must name exactly one project. Stop and report.")
project_id = matches[0][0]
with (scratch / "cloud.env").open("w") as env:
    env.write(f"export PROJECT_ID={shlex.quote(project_id)}\n")
    env.write(f"export SETTINGS_VERSIONS={shlex.quote(' '.join(name for _, name in matches))}\n")
print("settings versions:", [name.split("/parameters/", 1)[1] for _, name in matches])
PY
```

The REST logic was tested 2026-12-07 (one project matched). The Python client
version is checked against mocked responses only.

## Read a setting value

Read values only when the task needs them. Fetch the version from
`SETTINGS_VERSIONS` with `?view=FULL`. Use `render` only when the payload has
secret references. Keep values in shell variables. Print key names only.
