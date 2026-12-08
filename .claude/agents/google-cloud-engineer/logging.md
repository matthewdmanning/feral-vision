# Log buckets, sinks, and views

Sources: [Route log entries](https://docs.cloud.google.com/logging/docs/routing/overview),
[Configure log buckets](https://docs.cloud.google.com/logging/docs/buckets).

- **Log bucket:** a container in Cloud Logging that stores log entries. Each bucket sets how long it keeps its logs (the retention period).
  - Every project gets two buckets: `_Required` and `_Default`.
  - `_Required` keeps audit logs for 400 days. You cannot change that period.
  - `_Default` keeps logs for 30 days, unless you change it.
  - A log bucket is not a Cloud Storage bucket.
- **Log sink:** a routing rule. Its inclusion filter selects log entries. Its exclusion filters drop some of them. It sends the rest to a destination: a log bucket, Cloud Storage, BigQuery, or Pub/Sub.
  - Each sink checks every entry on its own, so two sinks can route the same entry.
  - A sink does not route entries that arrived before it existed.
  - An exclusion on the `_Default` sink stops those logs from being stored.
- **Log view:** a filtered subset of one log bucket. It controls who can read which logs.
  - Every bucket gets an `_AllLogs` view.
  - You grant access to a view with `roles/logging.viewAccessor` and an IAM condition.
