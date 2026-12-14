---
name: data-profiling
description: Validate the input schema and training-only summary.
---

# Data Profiling

## Decision contract
Check the development size, missingness, target balance and plausible ranges. Choose accept or stop if evidence is inadequate. Do not request test data or change the target. Report only observed facts.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
