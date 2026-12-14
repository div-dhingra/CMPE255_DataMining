---
name: model-selection
description: Choose a candidate suite before cross-validation.
---

# Model Selection

## Decision contract
Choose all models or linear-and-forest (both include dummy majority baseline). Fixed parameters, five stratified folds and balanced accuracy selection with lexical tie break. Record accuracy, precision, recall, F1, ROC AUC and average precision in addition to balanced accuracy. Never select from test metrics.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
