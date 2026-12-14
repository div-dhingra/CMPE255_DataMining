---
name: exploratory-analysis
description: Interpret training-only exploratory data and recommend an analysis emphasis.
---

# Exploratory Analysis

## Decision contract
Examine class balance, missingness and group survival rates. Choose missingness or subgroup emphasis for the chart. Do not interpret association as causation or use holdout data.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
