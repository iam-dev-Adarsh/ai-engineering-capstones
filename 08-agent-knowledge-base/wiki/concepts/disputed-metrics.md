---
type: concept
created: 2026-12-08
updated: 2026-12-08
---

# Disputed metrics

## Evidence ledger

### report-a-success-rate

- **Claim:** In the fictional fixed 100-task tool-agent benchmark, report A records 72 successful tasks.
- **Source date:** 2024-01-15
- **Source:** [Synthetic report A: fixed tool-agent benchmark](../sources/synthetic-metric-report-a.md).
- **Scope:** Synthetic fixture; same fictional benchmark definition as report B.
- **Metric key:** `fixture.tool-agent.fixed-100.success-rate.v1`
- **Reported value:** 72 successes out of 100

### report-b-success-rate

- **Claim:** In the fictional fixed 100-task tool-agent benchmark, report B records 81 successful tasks.
- **Source date:** 2024-02-15
- **Source:** [Synthetic report B: fixed tool-agent benchmark](../sources/synthetic-metric-report-b.md).
- **Scope:** Synthetic fixture; same fictional benchmark definition as report A.
- **Metric key:** `fixture.tool-agent.fixed-100.success-rate.v1`
- **Reported value:** 81 successes out of 100
- **Conflict note:** This differs from an earlier value with the same metric key. Both dated source claims are retained; no consensus is inferred.
