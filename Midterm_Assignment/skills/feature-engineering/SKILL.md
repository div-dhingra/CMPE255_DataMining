---
name: feature-engineering
description: Choose a bounded feature set available before the outcome.
---

# Feature Engineering

## Decision contract
Choose core (class, sex, age, fare, embarkation) or extended (core plus sibling/spouse and parent/child counts). Reject identifiers, names, ticket, cabin and outcome proxies. No target encoding or cross-row aggregates. Note group dependence and missingness.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
