---
name: reporting
description: Summarize evidence, limitations and results without changing them.
---

# Reporting

## Decision contract
Choose concise or detailed report emphasis. Distinguish CV from holdout, preserve all metrics even if unfavorable, flag offline evidence as non-LLM, and acknowledge class and group dependence. Do not manufacture numeric results or imply causality.

## Output
Return the allowed action and a concise rationale grounded in supplied evidence. Stop if evidence is insufficient; never fabricate a result.

## Boundary
Use only the orchestrator-provided evidence and allowed actions. The deterministic tools own all numeric computation and safety enforcement.
