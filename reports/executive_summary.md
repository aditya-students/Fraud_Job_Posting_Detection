# Executive Summary — Fraudulent Job Posting Detection Upgrade

## Objective
Upgrade the Fraudulent Job Posting Detection project from a standalone exploratory notebook and disconnected FastAPI prototype into a leakage-free, thoroughly benchmarked, tested, and production-ready ML system on the **17,880-row EMSCAD dataset** (4.84% fraud).

## Key Improvements Over Original Baseline

| Metric (Held-Out Test Set, `n=3,576`) | Original Saved LR (`t=0.50`) | Upgraded `LightGBM_Tuned` (`Train`-fit, `t=0.35`) | Final `LightGBM_Tuned` (`Train+Val` refit, `t=0.35`) |
|---|---:|---:|---:|
| **Fraud F1-Score** | 0.8669 | **0.8862** (+2.23% rel.) | **0.8843** (+2.01% rel.) |
| **Fraud Precision** | 0.8500 | **0.9474** (+11.46% rel.) | **0.9085** (+6.88% rel.) |
| **Fraud Recall** | **0.8844** | 0.8324 | 0.8613 |
| **PR-AUC (Average Precision)** | 0.9417 | 0.9342 | **0.9529** (+1.19% rel.) |
| **ROC-AUC** | **0.9936** | 0.9894 | 0.9927 |
| **False Positives (out of 3,403 legit)** | 27 | **8** (-70.4%) | **15** (-44.4%) |

- **5-Fold Stratified CV Stability (`Train+Val`, `n=14,304`):** `LightGBM (Balanced)` achieved **F1 = 0.8378 ± 0.0406** and **PR-AUC = 0.9086 ± 0.0302**, ranking #1 across all evaluated classifiers.
- **Duplicate-Free Holdout Verification:** Identified **1,814 exact text duplicates** in EMSCAD; under a strict `StratifiedGroupKFold` split with zero shared posting text across train/test, `LightGBM_Tuned` maintained **F1 = 0.8647**, **Recall = 0.8579**, and **PR-AUC = 0.9397**.
- **NLP & Imbalance Research Findings:**
  - `TF-IDF + Linear SVM / LR` outperformed frozen `all-MiniLM-L6-v2` SentenceTransformer embeddings by **+0.29 PR-AUC** (`0.9336` vs `0.6410`) at **55× faster inference** and **137× smaller model size**.
  - Class weighting (`class_weight='balanced'`) boosted LR fraud recall by **+21.97 pp** (`0.6705 -> 0.8902`), while SMOTE on SVD-reduced TF-IDF degraded F1 to `0.5698`.
- **Production Readiness:** Unified `final_fraud_pipeline.joblib` (**1.52 MB**) serves single requests at **33.5 ms median latency** (`37.2 ms` mean, `53.4 ms` P95) and batch requests at **398.3 predictions/sec**, backed by **13/13** passing `pytest` tests.
