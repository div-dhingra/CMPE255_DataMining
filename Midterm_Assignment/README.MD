# Skill-Driven Multi-Agent Data Science: Titanic

CMPE255 Data Mining — Midterm Assignment

## Objective

Build an end-to-end binary classification system that uses independently prompted Gemini agents and reusable `SKILL.md` decision contracts. Predict Titanic survival from passenger attributes available before the outcome. The goal is trustworthy evaluation, not a maximized leaderboard score.

**Execution status:** `artifacts/offline/` contains a real, reproducible scikit-learn experiment using deterministic reference decisions (not Gemini). The real Gemini mode is implemented but requires a local API key and has not been executed in the supplied environment. The final outer holdout was not scored in the offline run. Run the Gemini mode before submitting and include `artifacts/gemini/` in the repository. Do not describe the offline run as an LLM experiment.

## Walkthrough Video - https://youtu.be/urQ2Y7_KPvI

## Architecture

```mermaid
flowchart TD
    A[Load Titanic and reserve outer holdout] --> B[Supervisor: planning skill]
    B --> C[Data agent: training profile]
    C --> D[EDA agent: choose chart]
    D --> E[Preprocessing agent: choose imputation]
    E --> F[Feature agent: choose feature policy]
    F --> G[Modeling agent: choose candidate suite]
    G --> H[Python tools: stratified CV and fixed winner selection]
    H --> I[Deterministic integrity audit]
    I --> J[Independent Gemini critic]
    J -->|go| K[Lock configuration]
    J -->|stop| X[Stop before evaluation]
    K --> L[Evaluation agent: release or stop]
    L -->|release| M[Score locked model and baseline once]
    L -->|stop| X
    M --> N[Reporting agent and artifacts]
```

Each role has its own request, skill loaded from disk, bounded action space, evidence and rationale. A custom Python orchestrator passes decisions and computed artifacts to downstream roles. The agents are separate logical roles using the same configurable Gemini model, not nine separately trained LLMs. No generated code is executed. Numeric computation is delegated to reproducible Python tools. A Gemini decision can stop execution, select EDA emphasis, change the allowed imputation/feature policy or select a predefined model suite. The fixed split, evaluation protocol and candidate ranking cannot be overridden by an agent. There is no hidden automatic retry on a critic rejection. The reporting agent produces a rationale but cannot reopen model selection.

## Skill inventory

| Role | Skill | Decision/output |
|---|---|---|
| Supervisor | `planning` | proceed / stop |
| Data | `data-profiling` | accept / stop |
| EDA | `exploratory-analysis` | missingness / subgroups |
| Preprocessing | `preprocessing` | median / mean |
| Feature engineering | `feature-engineering` | core / extended |
| Modeling | `model-selection` | all / linear_and_forest |
| Independent critic | `leakage-audit` | go / stop |
| Evaluation | `holdout-evaluation` | release / stop |
| Reporting | `reporting` | concise / detailed emphasis and rationale |

The files are original assignment-specific implementations inspired by referenced public skill libraries and multi-agent workflows; no third-party skill package is vendored. See [SKILL_SOURCES.md](SKILL_SOURCES.md) for provenance. Each call logs the skill path and SHA-256, evidence, mode, allowed choices and actual response. This shows that skills are loaded and applied at runtime instead of simply listed in the repository.

## Setup and run

Python 3.11–3.13 recommended. The numerical experiment was tested with Python 3.13 and the pinned numerical dependencies.

```bash
cd Midterm_Assignment
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows PowerShell: use `py -m venv .venv`, `.venv\Scripts\Activate.ps1` and `Copy-Item .env.example .env` instead. Edit `.env` locally with your Gemini API key and a text-generation model available in your Google AI Studio project (the default is `gemini-3.8-flash`; model availability and free quotas vary by project). Never commit this file. See [Gemini API docs](https://ai.google.dev/gemini-api/docs) and [Python SDK](https://googleapis.github.io/python-genai/). The live pipeline makes nine role calls in a successful run. If quotas are tight, use an available Flash model from your project. No paid plan is required by the code, but free availability is not guaranteed.

```bash
# Real Gemini workflow; required to demonstrate the assignment's agent behavior
python main.py --mode gemini
# Verify safety tests (no API calls)
python -m pytest -q
```

If the dataset is not present locally, the script downloads the labeled 891-row CSV from the Data Science Dojo mirror. For a local copy, use `python main.py --mode gemini --data /path/to/train.csv`. No competition test CSV or leaderboard is used. See [data/README.md](data/README.md).

Optional offline reproducibility check (no Gemini SDK initialization, no API key):

```bash
python main.py --mode offline
```

This uses the outer development data only, with a separate 80/20 inner split. Offline and Gemini artifacts are stored in different directories. Do not repeatedly rerun the outer holdout. If a run stops before scoring, correct the issue and retry; the final evaluation marker is created **before** scoring and blocks subsequent Gemini runs in this checkout. If it stops after the marker, preserve the existing outputs and document the failure rather than deleting the marker to obtain a better score. A fresh checkout cannot enforce the marker across machines; the protocol relies on researcher integrity as well.

## Scientific protocol and reward-hacking prevention

1. Sort by unique passenger ID; reserve 20% with a fixed seed of 42 and stratify on `Survived`. The split uses labels only for stratification. No outer test features or labels are sent to pre-evaluation agents. Only row ID hashes and counts are recorded for verification.
2. Profile and explore training data only. The feature allowlist excludes `PassengerId`, name, ticket, cabin, target and post-outcome proxies such as boat/body/alive. Core features are class, sex, age, fare and embarkation; extended adds family counts. No target encoding or group-level aggregations.
3. Keep imputation, scaling, one-hot encoding and classifier inside `sklearn.pipeline.Pipeline`, fitting inside each training fold. The categorical encoder tolerates unknown categories.
4. Use fixed five-fold stratified CV and a dummy majority-class baseline. Candidate estimators: logistic regression, random forest and optionally gradient boosting, all with fixed hyperparameters. Rank non-dummy models by mean balanced accuracy, then lexical model name if tied. No hyperparameter search or threshold tuning.
5. Report accuracy, balanced accuracy, precision, recall, F1, ROC AUC and average precision (PR summary); retain all candidates and per-fold scores. Evaluate the locked winner and dummy baseline only, once on the reserved holdout. The default classifier decision threshold is used. Report confusion matrix and all metrics, including unfavorable results.
6. A deterministic audit checks disjoint IDs, allowlisted features, pipeline construction, baseline, metrics and the fixed CV winner. A separate critic must approve, followed by an evaluation release decision. The test suite injects forbidden columns, checks fold-local imputation, rejects missing baselines, and checks overlap and wrong-winner detection. These controls reduce foreseeable leakage but do not prove that every possible proxy or hidden dependency is absent.

### Offline verification (actual results; NOT final holdout)

- 891 total rows; 712 outer development rows and 179 reserved final rows.
- 569 inner training rows; 143 inner evaluation rows.
- Gradient boosting won CV on mean balanced accuracy (0.810). See the [complete offline report](artifacts/offline/REPORT.md).

| Model | Accuracy | Balanced accuracy | F1 | ROC AUC | Average precision |
|---|---:|---:|---:|---:|---:|
| Dummy baseline | 0.615 | 0.500 | 0.000 | 0.500 | 0.385 |
| Gradient boosting | 0.811 | 0.782 | 0.727 | 0.897 | 0.859 |

![CV comparison](artifacts/offline/cv_comparison.png)

![Confusion matrix](artifacts/offline/confusion_matrix.png)

### Limitations

Titanic is a small historical teaching dataset, and the row-level split may place related family/ticket passengers in separate partitions. Excluding ticket/name reduces direct memorization but cannot eliminate all group dependence. A future grouped-stratified sensitivity analysis should use an independently predeclared protocol; do not use the existing outer holdout for tuning. Sex/class associations reflect historical evacuation patterns and are not causal estimates or a recommendation for real-world decisions. Results may vary by agent policy, model version and dataset snapshot. Public Titanic labels are widely known, so the isolation is procedural, not a claim that the LLM has never seen the data. The LLM never receives raw holdout labels and does not generate predictions; scikit-learn does. CV fold SD is descriptive rather than a confidence interval. No second dataset or external validation is claimed.

## Artifacts and reproducibility

`artifacts/offline/` is the verified reference run. `artifacts/gemini/` is produced by the real run and is intentionally absent until execution.

| File | Evidence |
|---|---|
| `agent_trace.jsonl` | Agent decisions, source skill hashes and supplied evidence |
| `split_manifest.json` | Dataset SHA-256, split seeds, counts and ID hashes |
| `training_profile.json` | Training-only missingness and descriptive statistics |
| `cv_metrics.json` | All candidates, seven metrics, per-fold values, mean and SD |
| `audit.json` | Integrity checks and known limitations |
| `model_lock.json` | Frozen features, imputation, candidate suite and selected model |
| `evaluation.json` | All locked-evaluation metrics and confusion matrices |
| `run_manifest.json` | Versions, mode, model and evaluation scope |
| `REPORT.md` | Human-readable result tables and limitations |
| `eda.png`, `cv_comparison.png`, `confusion_matrix.png` | Generated figures |
| `evaluation_started.json` | Live-only one-shot guard |
| `test_results.txt` | Offline test output |

The data file and credentials are ignored by Git. The code, skill files, source notes, tests and experiment artifacts are intended for submission. The trained model is reproducible from the dataset and locked configuration; no binary model is required or included.
