# Experiment report

Mode: **gemini** — Gemini-directed experiment with reserved outer 20% holdout.

Training rows: 712; evaluation rows: 179. Primary selection metric: balanced accuracy. Locked model: **random_forest**.

## Development cross-validation (mean ± fold SD)

| Model | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.617 ± 0.003 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.383 ± 0.003 |
| logistic | 0.802 ± 0.014 | 0.783 ± 0.016 | 0.765 ± 0.027 | 0.700 ± 0.037 | 0.730 ± 0.022 | 0.853 ± 0.022 | 0.835 ± 0.022 |
| random_forest | 0.820 ± 0.025 | 0.791 ± 0.026 | 0.834 ± 0.060 | 0.666 ± 0.037 | 0.740 ± 0.036 | 0.869 ± 0.020 | 0.850 ± 0.032 |
| gradient_boosting | 0.812 ± 0.027 | 0.787 ± 0.027 | 0.807 ± 0.079 | 0.681 ± 0.057 | 0.735 ± 0.036 | 0.884 ± 0.021 | 0.857 ± 0.036 |

## Locked evaluation

| Model | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| selected (random_forest) | 0.799 | 0.755 | 0.867 | 0.565 | 0.684 | 0.839 | 0.819 |
| baseline (dummy) | 0.615 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.385 |

## Safeguards and limitations

No test-set model selection or threshold tuning. The baseline and selected pipeline were refit on training data and evaluated once. All preprocessing was fold-local. Row-level stratification does not isolate family or ticket groups; these dependencies may inflate estimates. The historical dataset is small, nonrepresentative and not causal; no external validation is claimed. Precision is defined as zero when no positives are predicted. Fold SD is not a confidence interval.

## Reporting agent decision

Supplied evidence contains cross-validation metrics across multiple models and a distinct holdout evaluation, requiring a detailed summary to preserve all available quantitative results.

See `agent_trace.jsonl`, `audit.json`, `model_lock.json`, `cv_metrics.json`, `evaluation.json` and the PNG charts for evidence.
