# Summary Checklist for Zero-Mutation Network Testing

| Goal | Recommended Tool | Approach | Mutates Live State? |
| --- | --- | --- | --- |
| Verify route & firewall path | Connectivity Tests (`google-cloud-network-management` `ReachabilityServiceClient`; LRO, `.result()`) | Control-plane simulation | No |
| Check live endpoint reachability | Cloud Monitoring Uptime Checks (GET / TCP) | Read-only probe | No |
| Validate IaC network changes | Terraform plan with read-only service account | Read-only API calls | No |
| Inspect live traffic drops | VPC Flow Logs / Firewall Logs queries | Passive log analysis | No |
| Verify network permissions | IAM Policy Troubleshooter (`troubleshootIamPolicy`) | Dry-run evaluation | No |
