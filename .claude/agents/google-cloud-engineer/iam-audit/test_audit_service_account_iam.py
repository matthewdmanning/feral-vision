"""Offline tests for audit_service_account_iam.py.

Uses the official google-api-python-client mock (HttpMockSequence), so no
request leaves the machine. Run from the repository root:

    uv run python -m pytest .claude/agents/google-cloud-engineer/iam-audit
"""

from __future__ import annotations

import json
import pathlib

import audit_service_account_iam as audit
import pytest
from googleapiclient.discovery import build
from googleapiclient.http import HttpMockSequence

HERE = pathlib.Path(__file__).parent
PROJECT = "demo-project"
SA = "app@runner.example"
COMPUTE_DEFAULT = audit.Labeler(PROJECT, "123", []).compute_default


class RecordingHttpMockSequence(HttpMockSequence):
    """HttpMockSequence that also records each request URI."""

    def __init__(self, iterable):
        super().__init__(iterable)
        self.uris: list[str] = []

    def request(self, uri, *args, **kwargs):
        self.uris.append(uri)
        return super().request(uri, *args, **kwargs)


def ok(body: dict) -> tuple[dict, str]:
    return {"status": "200"}, json.dumps(body)


def denied() -> tuple[dict, str]:
    return {"status": "403"}, json.dumps({"error": {"code": 403, "message": "denied"}})


def default_responses() -> dict[str, list[tuple[dict, str]]]:
    return {
        "crm": [
            ok({"projectNumber": "123"}),
            ok(
                {
                    "bindings": [
                        {"role": "roles/editor", "members": [f"serviceAccount:{SA}"]},
                        {
                            "role": "roles/storage.admin",
                            "members": [f"serviceAccount:{SA}"],
                        },
                    ]
                }
            ),
        ],
        "iam": [
            ok({"accounts": [{"email": SA, "displayName": "App runner"}]}),
            ok({"keys": []}),
        ],
        "storage": [
            ok(
                {
                    "items": [
                        {
                            "name": f"{PROJECT}-data",
                            "iamConfiguration": {
                                "uniformBucketLevelAccess": {"enabled": True},
                                "publicAccessPrevention": "enforced",
                            },
                        }
                    ]
                }
            ),
            ok({"bindings": []}),
        ],
        "compute": [ok({"items": {}})],
        "recommender": [ok({"recommendations": []})],
    }


def create_mock_services(responses: dict) -> tuple[dict, dict]:
    apis = {
        "crm": "cloudresourcemanager",
        "iam": "iam",
        "storage": "storage",
        "compute": "compute",
        "recommender": "recommender",
    }
    https = {key: RecordingHttpMockSequence(responses[key]) for key in apis}
    services = {
        key: build(name, "v1", http=https[key], static_discovery=True)
        for key, name in apis.items()
    }
    return services, https


def collect(responses: dict) -> tuple[audit.Ctx, dict]:
    services, https = create_mock_services(responses)
    return audit.collect(services, PROJECT), https


def test_load_rules_reads_every_rule_with_a_check() -> None:
    rules = audit.load_rules(HERE / "iam-best-practices.md")

    assert len(rules) == 13
    assert all(rule.check in audit.CHECKS for rule in rules)
    assert next(r for r in rules if r.rule_id == "LOG-01").options


def test_collect_follows_every_page() -> None:
    responses = default_responses()
    vm = {"name": "vm", "serviceAccounts": [{"email": SA}]}
    responses["compute"] = [
        ok({"items": {"zones/a": {"instances": [vm]}}, "nextPageToken": "p2"}),
        ok({"items": {"zones/b": {"instances": [vm, vm]}}}),
    ]
    responses["recommender"] = [
        ok({"recommendations": [{"description": "a"}], "nextPageToken": "p2"}),
        ok({"recommendations": [{"description": "b"}]}),
    ]

    ctx, https = collect(responses)

    assert len(ctx.vms) == 3
    assert len(ctx.recommendations) == 2
    assert "pageToken=p2" in https["compute"].uris[1]
    assert "pageToken=p2" in https["recommender"].uris[1]


def test_collect_requests_only_active_recommendations() -> None:
    _, https = collect(default_responses())

    assert "stateInfo.state%3A%22ACTIVE%22" in https["recommender"].uris[0]


def test_collect_requests_policy_version_3() -> None:
    _, https = collect(default_responses())

    assert "optionsRequestedPolicyVersion=3" in https["storage"].uris[1]


def test_disabled_keys_are_not_counted() -> None:
    responses = default_responses()
    responses["iam"][1] = ok(
        {"keys": [{"name": "k1"}, {"name": "k2", "disabled": True}]}
    )
    ctx, _ = collect(responses)

    problem, evidence, targets = audit.check_user_keys(ctx)

    assert problem is True
    assert targets == ["<sa:app-runner>: 1 keys"]


def test_only_disabled_keys_pass() -> None:
    responses = default_responses()
    responses["iam"][1] = ok({"keys": [{"name": "k1", "disabled": True}]})
    ctx, _ = collect(responses)

    assert audit.check_user_keys(ctx)[0] is False


def test_denied_optional_reads_are_not_checked() -> None:
    responses = default_responses()
    responses["compute"] = [denied()]
    responses["recommender"] = [denied()]
    ctx, _ = collect(responses)

    assert audit.check_vm_identity(ctx) == (None, ctx.errors["vms"], [])
    assert audit.check_iam_recommendations(ctx)[0] is None
    assert ctx.errors["vms"].startswith("VM read failed: 403")


def test_denied_key_reads_are_not_checked() -> None:
    responses = default_responses()
    responses["iam"][1] = denied()
    ctx, _ = collect(responses)

    assert audit.check_user_keys(ctx) == (
        None,
        "key list failed for 1 accounts",
        [],
    )


def test_denied_project_policy_exits_3() -> None:
    responses = default_responses()
    responses["crm"] = [denied()]

    with pytest.raises(SystemExit) as exit_info:
        collect(responses)

    assert exit_info.value.code == 3


def test_server_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("googleapiclient.http.time.sleep", lambda _: None)
    responses = default_responses()
    responses["crm"].insert(0, ({"status": "503"}, "{}"))

    ctx, https = collect(responses)

    assert len(https["crm"].uris) == 3
    assert ctx.labeler.number == "123"


def test_default_account_on_vm_fails() -> None:
    responses = default_responses()
    vm = {"name": "vm", "serviceAccounts": [{"email": COMPUTE_DEFAULT}]}
    responses["compute"] = [ok({"items": {"zones/a": {"instances": [vm]}}})]
    ctx, _ = collect(responses)

    problem, _, targets = audit.check_vm_identity(ctx)

    assert problem is True
    assert targets == ["<compute_default_sa>: attached to a VM"]


def test_report_redacts_real_names() -> None:
    ctx, _ = collect(default_responses())
    rules = audit.load_rules(HERE / "iam-best-practices.md")

    report = audit.build_report(rules, ctx, "iam-best-practices.md")

    assert PROJECT not in report
    assert SA not in report
    assert "SA-03 No basic roles on service accounts | high | ❌ Fail" in report
    assert "<sa:app-runner>" in report
