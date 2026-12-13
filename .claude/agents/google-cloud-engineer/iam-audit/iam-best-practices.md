# IAM best practices for service accounts

The reference for `audit_service_account_iam.py`. The script reads each rule below. It runs
the check named in `Check`. A rule without a matching check shows as
"Not checked".

## Rule format

- Heading: `### <ID> <title>`.
- `Check`: the check function in `audit_service_account_iam.py`.
- `Severity`: `high`, `medium`, or `low`.
- `Fail`: `fail` or `warn`. This is the result when the check finds a problem.
- `Fix`: the recommendation. The script adds the failing targets.
- `Options` (optional): two or more real choices, split with ` | `. A failing
  rule with options becomes a decision. A rule without options becomes a
  recommendation only.
- `Source`: the Google page for the rule.
- `Accept` (optional, repeatable): a reviewed grant that the rule must not
  report. Format: `<label>: role, role — reason`. The label is the report
  placeholder. Roles use the short form that the report shows.

## Keys and identity

### SA-01 No user-managed service account keys

- Check: user_keys
- Severity: high
- Fail: fail
- Fix: Delete the key. Use impersonation or an attached service account.
- Source: <https://docs.cloud.google.com/iam/docs/best-practices-service-accounts>

A key has no reliable record of who used it. Impersonation logs the human
principal.

### SA-02 Service agent roles only on service agents

- Check: service_agent_roles
- Severity: high
- Fail: fail
- Fix: Remove the service agent role. Grant a predefined role with only the needed permissions.
- Source: <https://docs.cloud.google.com/iam/docs/service-agents>

Google: "Do not grant service agent roles to any principals except service
agents." These roles are powerful and change without notice.

### SA-03 No basic roles on service accounts

- Check: basic_roles
- Severity: high
- Fail: fail
- Fix: Replace Owner, Editor, or Viewer with predefined roles.
- Source: <https://docs.cloud.google.com/iam/docs/service-account-permissions>

### SA-04 Default service accounts hold no roles

- Check: default_sa_roles
- Severity: medium
- Fail: fail
- Fix: Do not use default service accounts. Attach a custom service account.
- Options: Disable the default service account | Remove its roles and keep it enabled
- Source: <https://docs.cloud.google.com/iam/docs/best-practices-service-accounts>

Default service accounts get broad grants automatically. Any VM or service
that uses one gets every grant.

## Scope of grants

### SA-05 Storage roles on buckets, not on the project

- Check: project_level_storage
- Severity: medium
- Fail: fail
- Fix: Move the grant to the buckets the account uses.
- Source: <https://docs.cloud.google.com/iam/docs/best-practices-service-accounts>

### SA-06 No impersonation roles on the project

- Check: project_level_impersonation
- Severity: high
- Fail: fail
- Fix: Grant the role on the one service account, not on the project.
- Source: <https://docs.cloud.google.com/iam/docs/best-practices-service-accounts>

Google: "Don't grant access to service accounts at the Google Cloud project
or folder level."

### SA-07 Admin roles on the project are reviewed

- Check: project_admin_roles
- Severity: low
- Fail: warn
- Fix: Confirm the account needs admin. Else grant a narrower role.
- Source: <https://docs.cloud.google.com/iam/docs/best-practices-service-accounts>

An admin role often lets the holder change IAM on its resources.

### SA-08 No redundant bucket roles

- Check: redundant_bucket_roles
- Severity: low
- Fail: warn
- Fix: Remove the role that the larger role already includes.
- Source: <https://docs.cloud.google.com/storage/docs/access-control/iam-roles>

### SA-09 No unused permissions

- Check: iam_recommendations
- Severity: medium
- Fail: warn
- Fix: Apply the IAM role recommendation after review.
- Source: <https://docs.cloud.google.com/iam/docs/best-practices-service-accounts>

## Cloud Storage

### GCS-01 Uniform access and public access prevention

- Check: bucket_ubla_pap
- Severity: high
- Fail: fail
- Fix: Turn on uniform bucket-level access. Enforce public access prevention.
- Source: <https://docs.cloud.google.com/storage/docs/public-access-prevention>

### GCS-02 No public members

- Check: public_members
- Severity: high
- Fail: fail
- Fix: Remove allUsers and allAuthenticatedUsers.
- Source: <https://docs.cloud.google.com/storage/docs/public-access-prevention>

## Audit and compute

### LOG-01 Data Access audit logs for Cloud Storage

- Check: data_access_logs
- Severity: medium
- Fail: warn
- Fix: Add an audit config for storage.googleapis.com. This adds log ingestion cost.
- Options: Log DATA_WRITE only (lower cost) | Log DATA_READ and DATA_WRITE (full trace)
- Source: <https://docs.cloud.google.com/iam/docs/reference/rpc/google.iam.v1>

### VM-01 VMs use custom accounts

- Check: vm_identity
- Severity: medium
- Fail: fail
- Fix: Attach a custom least-privilege service account. Do not rely on access scopes.
- Source: <https://docs.cloud.google.com/iam/docs/best-practices-service-accounts>
 