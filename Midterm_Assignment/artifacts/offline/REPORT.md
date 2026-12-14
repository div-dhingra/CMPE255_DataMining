# Experiment report

Mode: **offline** — Offline deterministic smoke run on an inner development split; final holdout untouched; no Gemini API calls.

Training rows: 569; evaluation rows: 143. Primary selection metric: balanced accuracy. Locked model: **gradient_boosting**.

## Development cross-validation (mean ± fold SD)

| Model | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| dummy | 0.617 ± 0.004 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.500 ± 0.000 | 0.383 ± 0.004 |
| logistic | 0.803 ± 0.024 | 0.786 ± 0.029 | 0.762 ± 0.037 | 0.712 ± 0.066 | 0.734 ± 0.037 | 0.842 ± 0.033 | 0.826 ± 0.031 |
| random_forest | 0.831 ± 0.034 | 0.802 ± 0.045 | 0.854 ± 0.013 | 0.675 ± 0.095 | 0.751 ± 0.062 | 0.869 ± 0.040 | 0.852 ± 0.031 |
| gradient_boosting | 0.830 ± 0.030 | 0.810 ± 0.042 | 0.811 ± 0.018 | 0.726 ± 0.096 | 0.762 ± 0.054 | 0.881 ± 0.039 | 0.866 ± 0.035 |

## Locked evaluation

| Model | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| selected (gradient_boosting) | 0.811 | 0.782 | 0.818 | 0.655 | 0.727 | 0.897 | 0.859 |
| baseline (dummy) | 0.615 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.385 |

## Safeguards and limitations

No test-set model selection or threshold tuning. The baseline and selected pipeline were refit on training data and evaluated once. All preprocessing was fold-local. Row-level stratification does not isolate family or ticket groups; these dependencies may inflate estimates. The historical dataset is small, nonrepresentative and not causal; no external validation is claimed. Precision is defined as zero when no positives are predicted. Fold SD is not a confidence interval.

## Reporting agent decision

Deterministic offline reference policy; not a Gemini response.

See `agent_trace.jsonl`, `audit.json`, `model_lock.json`, `cv_metrics.json`, `evaluation.json` and the PNG charts for evidence.
