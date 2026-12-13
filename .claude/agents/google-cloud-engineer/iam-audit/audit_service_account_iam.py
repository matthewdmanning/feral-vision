"""Read-only IAM audit of one project against iam-best-practices.md.

Run through run_service_account_iam_audit.sh. Uses REST in one process, so no extra consoles open.
Prints a redacted Markdown report. Writes raw data and the placeholder map to
--out-dir; both hold real values and must stay out of the repository.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

TOOL = "[iam-audit]"
UA = "gcs-skills/1.0 (skill:google-cloud-storage-basics)"
BASIC_ROLES = {"roles/owner", "roles/editor", "roles/viewer"}
IMPERSONATION_ROLES = {
    "roles/iam.serviceAccountTokenCreator",
    "roles/iam.serviceAccountUser",
    "roles/iam.workloadIdentityUser",
    "roles/iam.serviceAccountKeyAdmin",
    "roles/iam.serviceAccountAdmin",
}
STORAGE_SUBSUMES = {
    "roles/storage.admin": {
        "roles/storage.objectAdmin",
        "roles/storage.objectUser",
        "roles/storage.objectCreator",
        "roles/storage.objectViewer",
    },
    "roles/storage.objectAdmin": {
        "roles/storage.objectUser",
        "roles/storage.objectCreator",
        "roles/storage.objectViewer",
    },
    "roles/storage.objectUser": {
        "roles/storage.objectCreator",
        "roles/storage.objectViewer",
    },
}
PUBLIC = {"allUsers", "allAuthenticatedUsers"}
ICON = {
    "pass": "✅ Pass",
    "warn": "⚠️ Warn",
    "fail": "❌ Fail",
    "skip": "➖ Not checked",
}
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}


def log(status: str, step: str, message: str) -> None:
    print(f"{TOOL} {status} {step} {message}", file=sys.stderr)


# ---------------------------------------------------------------- reference


@dataclass
class Rule:
    rule_id: str
    title: str
    check: str = ""
    severity: str = "medium"
    fail: str = "fail"
    fix: str = ""
    options: list[str] = field(default_factory=list)
    accepted: dict[str, set[str]] = field(default_factory=dict)


def load_rules(path: pathlib.Path) -> list[Rule]:
    rules: list[Rule] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^###\s+([A-Z]+-\d+)\s+(.+)$", line)
        if heading:
            rules.append(Rule(heading.group(1), heading.group(2).strip()))
            continue
        item = re.match(r"^-\s+(Check|Severity|Fail|Fix|Options|Accept):\s*(.+)$", line)
        if item and rules:
            key, value = item.group(1), item.group(2).strip()
            rule = rules[-1]
            if key == "Check":
                rule.check = value
            elif key == "Severity":
                rule.severity = value.lower()
            elif key == "Fail":
                rule.fail = value.lower()
            elif key == "Fix":
                rule.fix = value
            elif key == "Accept":
                who, _, rest = value.partition(": ")
                roles = rest.split(" — ", 1)[0]
                rule.accepted.setdefault(who, set()).update(
                    r.strip() for r in roles.split(",")
                )
            else:
                rule.options = [o.strip() for o in value.split("|") if o.strip()]
    return rules


# ---------------------------------------------------------------- REST


class ApiError(Exception):
    """A Google API call returned an HTTP error."""


class Api:
    def __init__(self, token: str, project: str):
        self.token, self.project = token, project

    def call(self, url: str, method: str = "GET", body: dict | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "x-goog-user-project": self.project,
                "Content-Type": "application/json",
                "User-Agent": UA,
            },
        )
        try:
            with urllib.request.urlopen(request) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            try:
                err = json.load(error).get("error", {})
            except ValueError:
                err = {"code": error.code}
            raise ApiError(error_text(err)) from error

    def list_all(self, url: str, field_name: str) -> list:
        items, page = [], ""
        sep = "&" if "?" in url else "?"
        while True:
            body = self.call(
                f"{url}{sep}pageToken={urllib.parse.quote(page)}" if page else url
            )
            items += body.get(field_name, [])
            page = body.get("nextPageToken", "")
            if not page:
                return items


def error_text(err: dict) -> str:
    reasons = [d["reason"] for d in err.get("details", []) if "reason" in d]
    return " ".join(
        [str(err.get("code", "?")), err.get("status", ""), *reasons]
    ).strip()


# ---------------------------------------------------------------- redaction


class Labeler:
    """Maps real names to stable placeholders."""

    def __init__(self, project: str, number: str, accounts: list[dict]):
        self.project, self.number = project, number
        self.compute_default = f"{number}-compute@developer.gserviceaccount.com"
        self.appspot_default = f"{project}@appspot.gserviceaccount.com"
        self.display = {a["email"]: a.get("displayName", "") for a in accounts}
        self.labels: dict[str, str] = {}

    def _new(self, base: str) -> str:
        label, n = base, 2
        while label in self.labels.values():
            label = f"{base[:-1]}_{n}>"
            n += 1
        return label

    def member(self, member: str) -> str:
        if member in PUBLIC:
            return member
        if member in self.labels:
            return self.labels[member]
        kind, _, who = member.partition(":")
        if kind == "serviceAccount" or "@" in member and not kind:
            who = who or member
            if who == self.compute_default:
                base = "<compute_default_sa>"
            elif who == self.appspot_default:
                base = "<appengine_default_sa>"
            elif who in self.display:
                slug = re.sub(r"[^a-z0-9]+", "-", self.display[who].lower()).strip("-")
                base = f"<sa:{slug or 'unnamed'}>"
            else:
                domain = who.split("@", 1)[-1].split(".")[0]
                domain = domain.replace(self.project, "<project_id>")
                base = f"<google_sa:{domain}>"
        elif kind in {"user", "group", "domain"}:
            base = f"<{kind}>"
        else:
            base = f"<{kind or 'member'}>"
        label = self._new(base if base.endswith(">") else base + ">")
        self.labels[member] = label
        return label

    def text(self, value: str) -> str:
        for real, label in sorted(self.labels.items(), key=lambda kv: -len(kv[0])):
            value = value.replace(real.partition(":")[2] or real, label)
        value = re.sub(r"[\w.+-]+@[\w.-]+", "<email>", value)
        return value.replace(self.project, "<project_id>").replace(
            self.number, "<project_number>"
        )


# ---------------------------------------------------------------- inventory


@dataclass
class Ctx:
    project: str
    labeler: Labeler
    accounts: list[dict]
    keys: dict[str, list]
    project_policy: dict
    buckets: list[dict]
    vms: list[dict] | dict
    recommendations: list[dict] | dict

    @property
    def managed(self) -> set[str]:
        return {a["email"] for a in self.accounts}

    def is_managed(self, member: str) -> bool:
        return (
            member.startswith("serviceAccount:")
            and member.split(":", 1)[1] in self.managed
        )

    def is_default(self, member: str) -> bool:
        email = member.split(":", 1)[-1]
        return email in {self.labeler.compute_default, self.labeler.appspot_default}

    def bindings(self, include_buckets: bool = True):
        """Yield (scope_label, role, member, conditional)."""
        for b in self.project_policy.get("bindings", []):
            for m in b.get("members", []):
                yield "project", b["role"], m, bool(b.get("condition"))
        if include_buckets:
            for bucket in self.buckets:
                for b in bucket["policy"].get("bindings", []):
                    for m in b.get("members", []):
                        yield bucket["label"], b["role"], m, bool(b.get("condition"))


def collect(api: Api, project: str) -> Ctx:
    log("CHECK", "PROJECT", "read project and IAM policy")
    meta = api.call(
        f"https://cloudresourcemanager.googleapis.com/v1/projects/{project}"
    )
    policy = api.call(
        f"https://cloudresourcemanager.googleapis.com/v1/projects/{project}:getIamPolicy",
        "POST",
        {"options": {"requestedPolicyVersion": 3}},
    )
    if "error" in meta or "error" in policy:
        log("FAIL", "PROJECT", error_text(meta if "error" in meta else policy))
        log(
            "NEXT",
            "PROJECT",
            "Check that the active account can read the project IAM policy.",
        )
        sys.exit(3)
    number = str(meta.get("projectNumber", ""))

    log("CHECK", "ACCOUNTS", "list service accounts")
    accounts = api.list_all(
        f"https://iam.googleapis.com/v1/projects/{project}/serviceAccounts?pageSize=100",
        "accounts",
    )
    if isinstance(accounts, dict):
        log("FAIL", "ACCOUNTS", error_text(accounts))
        sys.exit(3)
    labeler = Labeler(project, number, accounts)
    keys = {}
    for a in accounts:
        body = api.call(
            f"https://iam.googleapis.com/v1/projects/{project}/serviceAccounts/"
            f"{a['email']}/keys?keyTypes=USER_MANAGED"
        )
        keys[a["email"]] = body.get("keys", []) if "error" not in body else body
    log("PASS", "ACCOUNTS", f"{len(accounts)} service accounts")

    log("CHECK", "BUCKETS", "list buckets and IAM policies")
    raw_buckets = api.list_all(
        f"https://storage.googleapis.com/storage/v1/b?project={project}"
        "&maxResults=100&fields=items(name,iamConfiguration),nextPageToken",
        "items",
    )
    buckets = []
    if isinstance(raw_buckets, dict):
        log("INFO", "BUCKETS", f"bucket list failed: {error_text(raw_buckets)}")
        raw_buckets = []
    for i, b in enumerate(raw_buckets, 1):
        pol = api.call(
            f"https://storage.googleapis.com/storage/v1/b/{b['name']}/iam"
            "?optionsRequestedPolicyVersion=3"
        )
        buckets.append(
            {
                "name": b["name"],
                "label": f"<bucket_{i}>",
                "iam": b.get("iamConfiguration", {}),
                "policy": pol,
            }
        )
    log("PASS", "BUCKETS", f"{len(buckets)} buckets")

    log("CHECK", "VMS", "list VM service accounts")
    vm_body = api.call(
        f"https://compute.googleapis.com/compute/v1/projects/{project}/aggregated/instances"
        "?maxResults=500&fields=items/*/instances(name,serviceAccounts)"
    )
    vms = (
        vm_body
        if "error" in vm_body
        else [
            inst
            for zone in (vm_body.get("items") or {}).values()
            for inst in zone.get("instances", [])
        ]
    )

    log("CHECK", "RECOMMENDER", "list IAM role recommendations")
    recs = api.list_all(
        f"https://recommender.googleapis.com/v1/projects/{project}/locations/global/"
        "recommenders/google.iam.policy.Recommender/recommendations?pageSize=100",
        "recommendations",
    )
    return Ctx(project, labeler, accounts, keys, policy, buckets, vms, recs)


# ---------------------------------------------------------------- checks
# Each check returns (problem_found | None, evidence, targets).
# None means the input could not be read.


def _group(pairs) -> list[str]:
    grouped: dict[str, list[str]] = {}
    for who, what in pairs:
        grouped.setdefault(who, [])
        if what not in grouped[who]:
            grouped[who].append(what)
    return [f"{who}: {', '.join(sorted(v))}" for who, v in grouped.items()]


def _who(target: str) -> str:
    return target.split(": ", 1)[0]


def _count_by_who(targets: list[str]) -> str:
    return "; ".join(
        f"{_who(t)} holds {len(t.split(': ', 1)[1].split(', '))}" for t in targets
    )


def check_user_keys(c: Ctx):
    unread = [e for e, k in c.keys.items() if isinstance(k, dict)]
    found = [
        (c.labeler.member("serviceAccount:" + e), f"{len(k)} keys")
        for e, k in c.keys.items()
        if isinstance(k, list) and k
    ]
    if unread and not found:
        return None, f"key list failed for {len(unread)} accounts", []
    if found:
        return True, f"{len(found)} of {len(c.keys)} accounts have keys", _group(found)
    return False, f"0 user-managed keys on {len(c.keys)} accounts", []


def check_service_agent_roles(c: Ctx):
    hits = [
        (c.labeler.member(m), r.removeprefix("roles/"))
        for s, r, m, _ in c.bindings()
        if c.is_managed(m) and re.search(r"serviceagent", r, re.I)
    ]
    if hits:
        targets = _group(hits)
        return True, _count_by_who(targets), targets
    return False, "Only service agents hold service agent roles", []


def check_basic_roles(c: Ctx):
    hits = [
        (c.labeler.member(m), f"{r} on {s}")
        for s, r, m, _ in c.bindings()
        if m.startswith("serviceAccount:") and r in BASIC_ROLES
    ]
    if hits:
        return True, f"{len(hits)} basic role grants to service accounts", _group(hits)
    return False, "No service account holds Owner, Editor, or Viewer", []


def check_default_sa_roles(c: Ctx):
    disabled = {a["email"] for a in c.accounts if a.get("disabled")}
    hits = [
        (c.labeler.member(m), f"{r.removeprefix('roles/')} on {s}")
        for s, r, m, _ in c.bindings()
        if c.is_default(m) and m.split(":", 1)[1] not in disabled
    ]
    if hits:
        targets = _group(hits)
        return True, _count_by_who(targets), targets
    return False, "Default service accounts hold no roles", []


def check_project_level_storage(c: Ctx):
    hits = [
        (c.labeler.member(m), r.removeprefix("roles/"))
        for s, r, m, _ in c.bindings(False)
        if c.is_managed(m) and r.startswith("roles/storage.")
    ]
    if hits:
        targets = _group(hits)
        return True, _count_by_who(targets) + " on the project", targets
    return False, "All storage grants are on buckets", []


def check_project_level_impersonation(c: Ctx):
    hits = [
        (c.labeler.member(m), r.removeprefix("roles/"))
        for s, r, m, _ in c.bindings(False)
        if r in IMPERSONATION_ROLES
        and (c.is_managed(m) or not m.startswith("serviceAccount:"))
    ]
    if hits:
        return True, f"{len(hits)} project-level impersonation grants", _group(hits)
    return False, "No impersonation roles on the project, except service agents", []


def check_project_admin_roles(c: Ctx):
    hits = [
        (c.labeler.member(m), r.removeprefix("roles/"))
        for s, r, m, _ in c.bindings(False)
        if c.is_managed(m) and r.endswith(".admin")
    ]
    if hits:
        targets = _group(hits)
        return True, _count_by_who(targets) + " admin roles", targets
    return False, "No service account holds a project admin role", []


def check_redundant_bucket_roles(c: Ctx):
    hits = []
    for bucket in c.buckets:
        held: dict[str, set[str]] = {}
        for b in bucket["policy"].get("bindings", []):
            if b.get("condition"):
                continue
            for m in b.get("members", []):
                held.setdefault(m, set()).add(b["role"])
        for m, roles in held.items():
            for big in roles:
                for small in roles & STORAGE_SUBSUMES.get(big, set()):
                    hits.append(
                        (
                            c.labeler.member(m),
                            f"{small.removeprefix('roles/')} inside {big.removeprefix('roles/')} "
                            f"on {bucket['label']}",
                        )
                    )
    if hits:
        targets = _group(hits)
        return (
            True,
            "; ".join(f"{_who(t)}: {t.split(': ', 1)[1]}" for t in targets),
            targets,
        )
    return False, "No redundant bucket grants", []


def check_iam_recommendations(c: Ctx):
    if isinstance(c.recommendations, dict):
        return None, f"Recommender read failed: {error_text(c.recommendations)}", []
    if c.recommendations:
        targets = [
            c.labeler.text(r.get("description", "recommendation"))
            for r in c.recommendations
        ]
        return True, f"{len(targets)} open role recommendations", targets
    return False, "0 open role recommendations", []


def check_bucket_ubla_pap(c: Ctx):
    if not c.buckets:
        return None, "No buckets read", []
    bad = [
        b["label"]
        for b in c.buckets
        if not b["iam"].get("uniformBucketLevelAccess", {}).get("enabled")
        or b["iam"].get("publicAccessPrevention") != "enforced"
    ]
    if bad:
        return True, f"{len(bad)} of {len(c.buckets)} buckets lack UBLA or PAP", bad
    return False, f"All {len(c.buckets)} buckets: UBLA on, PAP enforced", []


def check_public_members(c: Ctx):
    hits = [
        (m, f"{r.removeprefix('roles/')} on {s}")
        for s, r, m, _ in c.bindings()
        if m in PUBLIC
    ]
    if hits:
        return True, f"{len(hits)} public grants", _group(hits)
    return False, "No public members", []


def check_data_access_logs(c: Ctx):
    types = {
        cfg.get("logType")
        for a in c.project_policy.get("auditConfigs", [])
        if a.get("service") in {"storage.googleapis.com", "allServices"}
        for cfg in a.get("auditLogConfigs", [])
    }
    missing = {"DATA_READ", "DATA_WRITE"} - types
    if missing:
        return (
            True,
            f"Missing for Cloud Storage: {', '.join(sorted(missing))}",
            ["Cloud Storage"],
        )
    return False, "DATA_READ and DATA_WRITE logged for Cloud Storage", []


def check_vm_identity(c: Ctx):
    if isinstance(c.vms, dict):
        return None, f"VM read failed: {error_text(c.vms)}", []
    hits = [
        (c.labeler.member("serviceAccount:" + s["email"]), "attached to a VM")
        for vm in c.vms
        for s in vm.get("serviceAccounts", [])
        if c.is_default("serviceAccount:" + s["email"])
    ]
    if hits:
        return True, f"{len(hits)} VMs use a default account", _group(hits)
    return False, f"{len(c.vms)} VMs; none use a default account", []


CHECKS = {
    name.removeprefix("check_"): fn
    for name, fn in globals().items()
    if name.startswith("check_")
}


# ---------------------------------------------------------------- report


def apply_accepted(
    targets: list[str], accepted: dict[str, set[str]]
) -> tuple[list[str], int]:
    """Drop reviewed grants from 'who: a, b' targets. Return kept targets and the drop count."""
    kept, dropped = [], 0
    for target in targets:
        who, _, items = target.partition(": ")
        all_items = items.split(", ")
        rest = [i for i in all_items if i not in accepted.get(who, set())]
        dropped += len(all_items) - len(rest)
        if rest:
            kept.append(f"{who}: {', '.join(rest)}")
    return kept, dropped


def build_report(rules: list[Rule], c: Ctx, reference: str) -> str:
    rows, recs, decisions, counts = (
        [],
        [],
        [],
        {"pass": 0, "warn": 0, "fail": 0, "skip": 0},
    )
    for i, rule in enumerate(rules, 1):
        fn = CHECKS.get(rule.check)
        if fn is None:
            status, evidence, targets = "skip", f"No check named `{rule.check}`", []
        else:
            problem, evidence, targets = fn(c)
            if problem and rule.accepted:
                targets, dropped = apply_accepted(targets, rule.accepted)
                if dropped:
                    problem = bool(targets)
                    evidence = (
                        f"{_count_by_who(targets)}; " if targets else ""
                    ) + f"{dropped} accepted grants"
            status = "skip" if problem is None else (rule.fail if problem else "pass")
        counts[status] += 1
        evidence = evidence.replace("|", "\\|")
        rows.append(
            f"| {i} | {rule.rule_id} {rule.title} | {rule.severity} | {ICON[status]} | {evidence} |"
        )
        if status in {"fail", "warn"}:
            entry = (
                SEVERITY_ORDER.get(rule.severity, 3),
                status != "fail",
                rule,
                targets,
            )
            (decisions if len(rule.options) > 1 else recs).append(entry)

    out = [
        "## IAM audit: <project_id>",
        "",
        f"Scope: {len(c.accounts)} service accounts, {len(c.buckets)} buckets, "
        f"{len(c.vms) if isinstance(c.vms, list) else '?'} VMs. Reference: `{reference}`, {len(rules)} rules.",
        f"Summary: {counts['fail']} fail, {counts['warn']} warn, {counts['pass']} pass, "
        f"{counts['skip']} not checked.",
        "",
        "| # | Rule | Severity | Result | Evidence |",
        "| --- | --- | --- | --- | --- |",
        *rows,
    ]
    if recs:
        out += [
            "",
            "### Recommendations",
            "",
            "Each change is a write. Each needs approval.",
            "",
        ]
        for n, (_, _, rule, targets) in enumerate(sorted(recs, key=lambda e: e[:2]), 1):
            out.append(f"{n}. **{rule.rule_id}** {rule.fix}")
            out += [f"   - {t}" for t in targets]
    if decisions:
        out += ["", "### Decisions", ""]
        for n, (_, _, rule, targets) in enumerate(
            sorted(decisions, key=lambda e: e[:2]), 1
        ):
            letters = " or ".join(
                f"({chr(97 + k)}) {o}" for k, o in enumerate(rule.options)
            )
            out.append(
                f"{n}. **{rule.rule_id}** Choose for {', '.join(_who(t) for t in targets)}: "
                f"{letters}."
            )
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--token-file", required=True, type=pathlib.Path)
    parser.add_argument("--reference", required=True, type=pathlib.Path)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()

    rules = load_rules(args.reference)
    if not rules:
        log("FAIL", "REFERENCE", "no rules found")
        return 2
    unknown = [r.rule_id for r in rules if r.check not in CHECKS]
    if unknown:
        log("INFO", "REFERENCE", f"rules without a check: {', '.join(unknown)}")

    api = Api(args.token_file.read_text().strip(), args.project)
    ctx = collect(api, args.project)
    report = build_report(rules, ctx, args.reference.name)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = {
        "project_policy": ctx.project_policy,
        "accounts": ctx.accounts,
        "keys": ctx.keys,
        "buckets": ctx.buckets,
        "vms": ctx.vms,
        "recommendations": ctx.recommendations,
    }
    (args.out_dir / "iam-audit-raw.json").write_text(json.dumps(raw, indent=1))
    (args.out_dir / "iam-audit-map.json").write_text(
        json.dumps(ctx.labeler.labels, indent=1)
    )
    (args.out_dir / "iam-audit-report.md").write_text(report, encoding="utf-8")
    log("RESULT", "AUDIT", f"report in {args.out_dir / 'iam-audit-report.md'}")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
