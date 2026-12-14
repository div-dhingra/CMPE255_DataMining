---
name: holdout-evaluation
description: Authorize a single locked-model evaluation.
---

# Holdout Evaluation

## Decision contract
Check that the critic and deterministic audit both passed and that candidate/feature/metric choices are frozen. Choose release or stop. Score the selected estimator and fixed dummy baseline once. Do not compare other candidates or retune thresholds on the holdout.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
