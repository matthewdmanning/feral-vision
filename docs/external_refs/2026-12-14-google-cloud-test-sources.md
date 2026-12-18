# Google Cloud test sources

Date: 2026-12-14. Context: issue #90 moved the cloud scripts from the `gcloud`
CLI to Google API clients. This file lists the sources for how to test that
code. Hand-written mocks of cloud resources are not valid tests in this repo.

Source labels:

- **Context7**: checked against the official docs through Context7.
- **Web search**: found by web search only. Check it again before you rely on it.
- **Unverified**: not checked. Do not rely on it.

## 1. Official mocks for Google API clients

The `google-api-python-client` package ships its own test mocks in
`googleapiclient.http`. Use them for unit tests. (Context7)

| Mock | Use | Source |
| --- | --- | --- |
| `HttpMockSequence` | Returns one `(headers, body)` pair for each request, in order. `request_sequence` records each request (uri, method, body, headers). | [HttpMockSequence](https://googleapis.github.io/google-api-python-client/docs/epy/googleapiclient.http.HttpMockSequence-class.html) |
| `RequestMockBuilder` | Maps a method ID (`rpcName` in the discovery document) to a response. `check_unexpected=True` fails on a method with no response. | [RequestMockBuilder](https://googleapis.github.io/google-api-python-client/docs/epy/googleapiclient.http.RequestMockBuilder-class.html) |

- Use `request_sequence` to assert on requests. Do not write a recording
  subclass.
- The first response must be the discovery document. Build the client with
  `static_discovery=False`.

## 2. APIs with no local emulator

A web search found no official local emulator for these APIs. (Web search)

- Artifact Registry
- Compute Engine
- Parameter Manager
- Resource Manager
- IAM

Some third-party emulators exist. They are not official, so do not use them.

- Unit tests: use `HttpMockSequence`.
- Integration tests: use the live tests in section 4.
- `cloud/submit_cloud_build.py` is unit-tested with `HttpMockSequence`. Only a
  real build tests the build itself.

## 3. Network checks without changes to the network

Source: the operator's checklist `tmp.gcs-connectivity-tests.md`.

| Goal | Tool | Changes the network? | Status |
| --- | --- | --- | --- |
| Check the route and firewall path | Connectivity Tests through the `google-cloud-network-management` package (see below) | No. It simulates the path. `create` adds a test resource to the project. | Web search: [ReachabilityServiceClient](https://docs.cloud.google.com/python/docs/reference/networkmanagement/latest/google.cloud.network_management_v1.services.reachability_service.ReachabilityServiceClient), [ConnectivityTest](https://docs.cloud.google.com/python/docs/reference/networkmanagement/latest/google.cloud.network_management_v1.types.ConnectivityTest) |
| Check one permission of one principal | IAM Policy Troubleshooter: `create_service("policytroubleshooter", "v3").iam().troubleshoot(...)` | No. It evaluates the allow and deny policies. | Context7: [troubleshoot-policy iam](https://docs.cloud.google.com/sdk/gcloud/reference/policy-intelligence/troubleshoot-policy/iam); method from the bundled `policytroubleshooter` v3 discovery document |
| Check that a live endpoint answers | Cloud Monitoring uptime checks (GET or TCP) | No | Unverified |
| Check Terraform network changes | `terraform plan` with a read-only service account | No | Unverified. Operator only, never in CI |
| Find dropped traffic | Queries on VPC Flow Logs and Firewall Logs | No | Unverified |

Connectivity Tests from Python (Web search, reference version 1.36.0 and
later):

- Use `ReachabilityServiceClient`, or `ReachabilityServiceAsyncClient`, in
  `google.cloud.network_management_v1`.
- Connectivity Tests are long-running operations (LROs).
  `create_connectivity_test` and `rerun_connectivity_test` return an operation
  handle. Call `.result()` on it to get the `ConnectivityTest`. With the async
  client, use `await operation.result()`.
- `create_connectivity_test` takes a `CreateConnectivityTestRequest` with
  `parent="projects/{project}/locations/global"`, `test_id`, and `resource`.
  `test_id` holds 1 to 40 lowercase letters, numbers, and hyphens.
- `rerun_connectivity_test` and `delete_connectivity_test` take the
  test `name`: `projects/{project}/locations/global/connectivityTests/{test_id}`.
  Delete also returns an operation.
- The verdict is `reachability_details.result`. Its values include
  `REACHABLE`, `UNREACHABLE`, `AMBIGUOUS`, and `UNDETERMINED`.
- The simulated packet trace is `reachability_details.traces`. With
  `round_trip`, the return path is in `return_reachability_details`.
- This package is not a project dependency yet.

- The IAM Policy Troubleshooter checks one permission. It is not the IAM
  audit script. Never run the IAM audit live.

## 4. Live tests in this repo

- Mark live tests with an opt-in pytest marker. Skip them by default.
- Run live tests only on an operator machine. Never run them in CI or hooks.
- Keep live tests read-only, unless an approved test prefix exists for writes.
- Never put project IDs, bucket names, or digests in test code or output.

Read-only calls that passed live on 2026-12-14:

- `resolve_project_id.py --export`
- `load_training_parameters`, with `PROJECT_ID` set first
- `check_training_image.py`
