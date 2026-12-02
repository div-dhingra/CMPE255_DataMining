# Exploratory Data Analysis — Tabular, Time Series & AI Agents

This project compares conventional data science workflows and agent-driven exploratory data analysis on two public datasets. The notebooks are self-contained and intended for Google Colab.

> **Execution status:** Notebook source is prepared. The original dataset downloads and third-party package/API execution were unavailable in the authoring environment. The core manual EDA, preprocessing, clustering, feature selection, scikit-learn models and diagnostic code for both Part 1 notebooks passed a smoke test with synthetic fixtures, not the real datasets. No fixture data or simulated metrics are included. Run the notebooks on the actual data and save their outputs before submitting. AutoViz, AutoViML and the live agent are not yet execution-verified.

## Video walkthroughs (replace placeholders before submission)

- Part 1 — Tabular and time-series EDA, preprocessing and AutoML: **ADD_YOUTUBE_URL_PART_1**
- Part 2 — Agentic EDA and user journey: **ADD_YOUTUBE_URL_PART_2**

## Repository map

| File | Purpose |
|---|---|
| [part1/tabular_airbnb.ipynb](part1/tabular_airbnb.ipynb) | NYC listing price analysis and regression |
| [part1/timeseries_air_quality.ipynb](part1/timeseries_air_quality.ipynb) | Beijing hourly PM2.5 analysis and one-hour-ahead forecasting |
| [part2/agentic_eda.ipynb](part2/agentic_eda.ipynb) | AI Data Science Team EDA Tools Agent |
| [VIDEO_WALKTHROUGH.md](VIDEO_WALKTHROUGH.md) | Recording scripts and visual demonstration cues |
| [RUN_GUIDE.md](RUN_GUIDE.md) | Execution, free API setup and submission checklist |
| [visualizations/](visualizations/) | Destination for generated figures (optional; notebook outputs required) |

## Datasets

| Dataset | Source | Expected size | Goal |
|---|---|---:|---|
| New York City Airbnb Open Data, 2019 | [Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data), [CSV mirror](https://github.com/YueminLi/Airbnb_NYC_2019) | 48,895 rows | Nightly asking-price regression (USD) |
| Beijing PM2.5, 2010–2014 | [Kaggle mirror](https://www.kaggle.com/dongeorge/predicting-air-quality-lstm/data), [UCI original](https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data) | 43,824 hourly rows | Forecast observed PM2.5 at t+1 (µg/m³) |

The notebooks fetch public CSVs directly; if a download fails, upload the original CSV to the Colab runtime under the filename specified in its load cell. Raw files are not redistributed in this repository. Beijing data citation: Chen, S. (2017), *Beijing PM2.5*, UCI Machine Learning Repository, https://doi.org/10.24432/C5JS49.

## Part 1 — Methodology

1. Audit raw dimensions, data types, missingness, duplicate records, distributions, correlations and group/time patterns. Supplement manual EDA with AutoViz.
2. Apply validity rules; for time series, reconstruct hourly index and construct causal lags and rolling statistics. Do not fill missing forecast targets.
3. Split first (random holdout for Airbnb; chronological 2014 holdout for Beijing). Fit imputation, scaling and categorical encoding to training data only.
4. Flag and remove unusual training feature vectors with IsolationForest; compare against keeping all training observations. Preserve valid extremes in the holdout.
5. Use K-means and silhouette scoring for clustering; create centroid-distance features and apply F-test feature selection using training data.
6. Compare median, Ridge, Random Forest, gradient boosting and persistence (time series only), plus multiple AutoViML model families. Report MAE, RMSE and R² with residual/forecast plots.

**Interpretation:** Real numerical findings are printed in each notebook at runtime. AutoViML uses a capped training sample to limit compute; this is not an equal-compute comparison. Its generic internal CV is not time-aware; the chronological holdout remains untouched during training. The lowest holdout error is descriptive, not an unbiased estimate after selecting the winner.

## Part 2 — Agentic workflow

The [AI Data Science Team](https://github.com/business-science/ai-data-science-team) EDA Tools Agent receives a natural-language question and data, selects tools, returns an explanation, and records tool calls and artifacts. The notebook uses a free-tier Gemini model when available or a local Ollama model. It analyzes a reproducible Airbnb sample and 2014 Beijing slice. Different sample scopes may produce different results from the full-dataset EDA. Validate claims using recorded tool evidence; an LLM explanation alone is not sufficient.

## Reproduce

See [RUN_GUIDE.md](RUN_GUIDE.md). Run each notebook in its own fresh Colab runtime to avoid dependency conflicts. Download the executed `.ipynb` files (with outputs preserved), replace the three originals here, add the YouTube links above, and upload the repository to GitHub. Submit the public/shareable repository URL according to course instructions.

## References

- [AutoViML](https://github.com/AutoViML/Auto_ViML) — automated model fitting and selection.
- [AutoViz](https://github.com/AutoViML/AutoViz) — automated visual EDA.
- [AI Data Science Team](https://github.com/business-science/ai-data-science-team) — tool-calling agent framework.
- [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) and [Google AI Studio keys](https://aistudio.google.com/apikey) — free-tier availability and credentials.
- [Ollama](https://ollama.com/) — optional local inference.
