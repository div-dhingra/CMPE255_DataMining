---
name: planning
description: Define a classification plan before training.
---

# Planning

## Decision contract
Review the fixed target, prediction time, primary balanced accuracy and stratified 80/20 outer split. Choose proceed or stop; do not optimize against the holdout. Identify limitations of historical passenger data and row-level evaluation.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
