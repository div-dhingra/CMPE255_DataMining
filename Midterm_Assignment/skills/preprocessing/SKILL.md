---
name: preprocessing
description: Select a safe fold-local preprocessing policy.
---

# Preprocessing

## Decision contract
Choose median or mean numeric imputation; prefer median for skew or outliers. Categorical mode and unknown-safe one-hot encoding are fixed. Scaling and imputation must be fitted inside each training fold, never globally.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
