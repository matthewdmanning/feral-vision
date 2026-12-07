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
- User credentials need the header `x-goog-user-project`.

## Discovery script

Set `scratch` to the session scratchpad. The script makes two `gcloud` calls.
Python does all other requests in one process, so no extra consoles open. It
prints counts and parameter paths only. It writes `PROJECT_ID` and
`SETTINGS_VERSIONS` to `$scratch/cloud.env`.

```bash
command -v gcloud >/dev/null || { echo "gcloud is not on PATH." >&2; exit 1; }
umask 077
printf '%s' "$(gcloud auth print-access-token | tr -d '\r')" > "$scratch/token"
gcloud projects list --limit=50 --format='csv[no-heading](projectId,name)' | tr -d '\r' > "$scratch/projects.csv"
python -I - "$scratch" <<'PY'
import base64, csv, json, pathlib, shlex, sys, urllib.error, urllib.request

scratch = pathlib.Path(sys.argv[1])
token = (scratch / "token").read_text()
projects = dict(csv.reader((scratch / "projects.csv").open()))
api = "https://parametermanager.googleapis.com/v1"


def get(url, project):
    request = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}", "x-goog-user-project": project})
    try:
        with urllib.request.urlopen(request) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        return {"error": json.load(error).get("error", {})}


def list_all(url, project, field):
    items, page = [], ""
    while True:
        body = get(f"{url}?pageSize=100&pageToken={page}", project)
        if "error" in body:
            return None
        items += body.get(field, [])
        page = body.get("nextPageToken")
        if not page:
            return items


matches = []
for project_id in projects:
    locations = list_all(f"{api}/projects/{project_id}/locations", project_id, "locations")
    if locations is None:
        continue  # API disabled or no access
    for location in locations:
        parameters = list_all(f"{api}/{location['name']}/parameters", project_id, "parameters") or []
        for parameter in parameters:
            versions = list_all(f"{api}/{parameter['name']}/versions", project_id, "parameterVersions") or []
            enabled = [v for v in versions if not v.get("disabled")]
            if not enabled:
                continue
            newest = max(enabled, key=lambda v: v["createTime"])
            body = get(f"{api}/{newest['name']}?view=FULL", project_id)
            text = base64.b64decode(body.get("payload", {}).get("data", "")).decode(errors="replace")
            if projects[project_id] and projects[project_id] in text:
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
status=$?
rm -f "$scratch/token" "$scratch/projects.csv"
exit $status
```

Tested 2026-12-07: one project matched, in about 18 seconds.

## Read a setting value

Read values only when the task needs them. Fetch the version from
`SETTINGS_VERSIONS` with `?view=FULL`. Use `render` only when the payload has
secret references. Keep values in shell variables. Print key names only.
