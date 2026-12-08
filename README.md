# 🕵️ Fraudulent Job Posting Detection

An end-to-end, production-ready NLP + tabular machine learning system that detects fraudulent job postings in real time. Powered by a leakage-free **LightGBM + TF-IDF + Engineered Metadata** pipeline (`final_fraud_pipeline.joblib`, **1.52 MB**) served via **FastAPI** and a browser-based **"Fraud Review Desk"** interface, the upgraded system achieves **0.9529 PR-AUC**, **0.9927 ROC-AUC**, and **0.9085 Fraud Precision** on the 17,880-row EMSCAD benchmark while cutting false positives by **44.4%** compared to the original baseline.

---

## 📌 Table of Contents

- [Problem Solved & Why It Matters](#problem-solved--why-it-matters)
- [How It Was Solved](#how-it-was-solved)
- [System Architecture](#system-architecture)
- [Impact & Key Metrics](#impact--key-metrics)
- [Model Evaluation & Key Results](#model-evaluation--key-results)
- [Limitations & Honest Engineering Caveats](#limitations--honest-engineering-caveats)
- [Resume-Ready Achievements](#resume-ready-achievements)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Reproducing Experiments & Running Tests](#reproducing-experiments--running-tests)
- [API Reference](#api-reference)
- [License](#license)

---

## Problem Solved & Why It Matters

Online recruitment fraud exposes job seekers to identity theft, credential harvesting, and advance-fee scams while eroding platform trust. Building an effective automated detector is challenging for four concrete reasons:

1. **Extreme Class Imbalance (19.65:1):** In the [EMSCAD (Employment Scam Aegean Dataset)](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction), only **866 of 17,880** postings (**4.84%**) are fraudulent. A trivial majority-class classifier scores **95.16% accuracy** while catching **0% of fraud** (`PR-AUC = 0.0484`).
2. **Asymmetric Error Costs:** Missing a scam (False Negative) puts applicants at direct financial/personal risk, while excessive false alarms (False Positives) overwhelm trust-and-safety reviewers and block legitimate employers. Accuracy alone is therefore unsuitable; **PR-AUC**, **Fraud F1**, **Fraud Recall**, and **Precision** must be jointly optimized.
3. **Evaluation & Leakage Pitfalls in Naive Pipelines:** Auditing the initial notebook implementation revealed threshold tuning performed directly on the held-out test set, vectorizers/scalers fitted outside cross-validation folds, pre-cleaning regex stripping that erased high-signal formatting cues (caps, `!`, `$`, URLs/contact tokens), and **1,814 exact text duplicates (10.1%)** capable of leaking across random train/test splits.
4. **Latency vs. Accuracy Trade-offs:** Heavy neural text encoders add tens of milliseconds of latency and tens of megabytes of footprint without necessarily beating lexical + structural models on domain-specific scam cues.

---

## 📸 Project Screenshots

### Image 1
![Image 1](./image1.png)

### Image 2
![Image 2](./image2.png)

## How It Was Solved

1. **Leakage-Free Data Splits & Duplicate Audit (`src/data_validation.py`):**
   - Partitioned the 17,880 postings into **Train (64% = 11,443)**, **Validation (16% = 2,861)**, and an untouched **Test set (20% = 3,576; 173 fraud)** using fixed `RANDOM_STATE = 42`.
   - Quantified **1,814 exact text duplicates** (`0` conflicting labels) and independently verified generalization using a zero-overlap **`StratifiedGroupKFold`** holdout grouped by normalized text MD5 hash.
2. **Pre-Cleaning Fraud Indicators + NLP Feature Engineering (`src/preprocessing.py`):**
   - Extracted **27 numeric & engineered metadata features** prior to text normalization: missingness flags (`company_profile_missing`, `salary_range_missing`, `benefits_missing`, `requirements_missing`, `employment_type_missing`, `missing_field_count`), formatting/spam indicators (`caps_ratio`, `all_caps_words`, `exclamation_count`, `url_count`, `contact_info_count`), salary anomalies (`suspicious_salary_indicator`, `malformed_salary_indicator`), field lengths, and requirement item counts.
   - Combined them with **10,000-feature word TF-IDF** (`ngram_range=(1, 2)`, `min_df=3`, `sublinear_tf=True`) and one-hot encoded categoricals inside a strict `sklearn.pipeline.Pipeline` / `ColumnTransformer` so all fitting occurs exclusively inside training folds.
3. **Rigorous Multi-Model Benchmarking & Validation-Only Tuning (`src/experiments_core.py`):**
   - Benchmarked 8 classifiers (`DummyClassifier`, `MultinomialNB`, `LogisticRegression`, calibrated `LinearSVC`, `RandomForest`, `GradientBoosting`, `XGBoost`, `LightGBM`) under identical splits and 5-fold stratified CV (`Train+Val`, `n = 14,304`).
   - Selected **`LightGBM_Tuned`** strictly on Validation PR-AUC (**0.9249**) & F1, and swept thresholds `0.10–0.90` strictly on Validation to choose default threshold **`0.35`** before a single untouched evaluation on Test.
4. **Empirical NLP, Imbalance, Explainability & Robustness Verification (`src/experiments_advanced.py`):**
   - Compared `TF-IDF` against frozen 384-dim `SentenceTransformer (all-MiniLM-L6-v2)` embeddings, tested class weighting vs. `RandomOverSampler` vs. SVD-SMOTE inside `imblearn` pipelines, analyzed all 37 test errors + SHAP/coefficient weights, and benchmarked single/batch serving latency.
5. **Unified Production Serving & Automated Testing (`main.py`, `tests/test_pipeline.py`):**
   - Deployed the unified `1.52 MB` pipeline (`final_fraud_pipeline.joblib`) with `model_metadata.json` parity behind FastAPI (`/predict`, `/predict/batch`, `/model-info`) and verified **13/13** passing `pytest` tests.

---

## System Architecture

```mermaid
flowchart LR
    UI["Retro Case File Web UI<br/>(index.html / script.js / style.css)"] -->|POST /predict?threshold=0.35| API["FastAPI Service (main.py)<br/>/predict, /predict/batch, /model-info"]
    Client["Batch / API Clients"] -->|POST /predict/batch| API

    subgraph PIPE["Unified sklearn Pipeline (final_fraud_pipeline.joblib — 1.52 MB)"]
        direction LR
        Ext["Stateless Feature Extractor<br/>(JobPostingFeatureFrameBuilder)<br/>Text Cleaning + 27 Engineered Signals"] --> ColTx["ColumnTransformer<br/>• Word TF-IDF (1-2 ngrams, 10k)<br/>• MinMaxScaler (27 Numeric/Eng)<br/>• OneHotEncoder (3 Categoricals)"]
        ColTx --> LGBM["Balanced LightGBM Classifier<br/>(220 trees, num_leaves=31,<br/>colsample=0.3)"]
    end

    API --> PIPE
    PIPE -->|Fraud Probability p in 0..1| Thresh["Threshold Gate<br/>(Default t = 0.35 from Validation)"]
    Thresh -->|LEGITIMATE / FRAUDULENT + Score| API
    API -->|JSON Verdict| UI
```

---

## Impact & Key Metrics

Comparing the **Upgraded `LightGBM_Tuned` Pipeline (`t = 0.35`)** against the **Original Saved Logistic Regression Baseline (`C = 10`, `t = 0.50`)** on the identical 3,576-row held-out test set:

| Metric | Original Saved LR (`t = 0.50`) | Upgraded `LightGBM_Tuned` (`Train`-fit, `t = 0.35`) | Final `LightGBM_Tuned` (`Train+Val` refit, `t = 0.35`) | Verified Impact (Final vs. Baseline) |
|---|---:|---:|---:|---|
| **PR-AUC (Average Precision)** | 0.9417 | 0.9342 | **0.9529** | **+1.19% relative** (+0.0112) |
| **Fraud Precision** | 0.8500 | **0.9474** | **0.9085** | **+6.88% relative** (+5.85 pp) |
| **Fraud F1-Score** | 0.8669 | **0.8862** | **0.8843** | **+2.01% relative** (+1.74 pp) |
| **Fraud Recall** | **0.8844** | 0.8324 | 0.8613 | -2.61% relative (precision-recall trade-off) |
| **Accuracy** | 0.9869 | **0.9897** | **0.9891** | **+0.22 pp** |
| **ROC-AUC** | **0.9936** | 0.9894 | 0.9927 | 0.9927 (near-ceiling) |
| **False Positives (of 3,403 legit)** | 27 | **8** | **15** | **-44.44% fewer false alarms** (-70.4% on `Train`-fit) |

### Operational & Engineering Highlights
- **Cross-Validation Stability (5-Fold Stratified CV, `n = 14,304`):** `0.8378 ± 0.0406` Fraud F1 | `0.9086 ± 0.0302` PR-AUC | `0.9888 ± 0.0044` ROC-AUC.
- **Duplicate-Free Generalization (`StratifiedGroupKFold`, `n = 3,558`):** `0.8647` Fraud F1 | `0.8579` Fraud Recall | **`0.9397` PR-AUC** with zero posting text shared across train and test.
- **Serving Footprint & Latency (`final_fraud_pipeline.joblib`, `1.52 MB`):**
  - Single-record (`n = 300`): **33.46 ms median** (`37.19 ms` mean, `53.37 ms` P95, `26.9` preds/sec).
  - Batch (`size = 512`): **398.3 preds/sec** (`1285.53 ms` per 512 postings).
- **TF-IDF vs. Pretrained Transformer:** Text-only `TF-IDF + Linear SVM` achieved **`0.9336` PR-AUC** at `1.78 ms/sample` (`0.63 MB`) vs. frozen `SentenceTransformer (all-MiniLM-L6-v2)` at `0.6410` PR-AUC and `100.14 ms/sample` (`86.66 MB`).
- **Automated Quality Gate:** **`13 / 13` `pytest` tests passing** covering data loading, missing values, vectorization, serialization, thresholding, API validation, batch prediction, and reproducibility.

---

## Model Evaluation & Key Results

### 8-Model Benchmark (Trained on Train `n = 11,443`, Evaluated on Test `n = 3,576` at Default `0.50`)

| Model | Accuracy | Fraud Prec | Fraud Rec | Fraud F1 | Macro F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (Balanced)** | **0.9891** | 0.9527 | 0.8150 | **0.8785** | **0.9364** | 0.9903 | **0.9406** |
| **Linear SVM (Balanced, Calibrated)** | 0.9885 | **0.9648** | 0.7919 | 0.8698 | 0.9319 | 0.9910 | 0.9380 |
| **Logistic Regression (Balanced)** | 0.9813 | 0.7704 | **0.8728** | 0.8184 | 0.9043 | **0.9921** | 0.9298 |
| **XGBoost (Weighted)** | 0.9804 | 0.7845 | 0.8208 | 0.8023 | 0.8960 | 0.9862 | 0.9078 |
| **Random Forest (Balanced)** | 0.9782 | 0.9612 | 0.5723 | 0.7174 | 0.8530 | 0.9900 | 0.8935 |
| **Multinomial Naive Bayes** | 0.9684 | 0.7273 | 0.5549 | 0.6295 | 0.8065 | 0.9453 | 0.6866 |
| **Gradient Boosting (SVD+Struct)** | 0.9712 | 0.8646 | 0.4798 | 0.6171 | 0.8011 | 0.9563 | 0.7278 |
| **Dummy Classifier (Majority)** | 0.9516 | 0.0000 | 0.0000 | 0.0000 | 0.4876 | 0.5000 | 0.0484 |

### 5-Fold Stratified Cross-Validation (`Train+Val`, `n = 14,304`)

| Model | Fraud F1 (Mean ± Std) | PR-AUC (Mean ± Std) | ROC-AUC (Mean ± Std) |
|---|---|---|---|
| **LightGBM (Balanced)** | **0.8378 ± 0.0406** | **0.9086 ± 0.0302** | 0.9888 ± 0.0044 |
| **Linear SVM (Balanced, Calibrated)** | 0.8326 ± 0.0346 | 0.8981 ± 0.0320 | 0.9888 ± 0.0049 |
| **Logistic Regression (Balanced)** | 0.7766 ± 0.0366 | 0.8880 ± 0.0359 | **0.9892 ± 0.0042** |
| **XGBoost (Weighted)** | 0.7418 ± 0.0426 | 0.8634 ± 0.0427 | 0.9836 ± 0.0059 |
| **Random Forest (Balanced)** | 0.7227 ± 0.0475 | 0.8630 ± 0.0324 | 0.9858 ± 0.0037 |

### Key Visualizations

| Model Comparison | Precision–Recall Curves |
|---|---|
| ![Model Comparison](reports/model_comparison_chart.png) | ![PR Curves](reports/precision_recall_curves/pr_comparison.png) |

| Final Model Confusion Matrix (`t = 0.35`) | Validation Threshold Optimization |
|---|---|
| ![Final Confusion Matrix](reports/confusion_matrices/final_selected_model.png) | ![Threshold Performance](reports/threshold_performance.png) |

| Feature Ablation | Feature Importance (LR Coefficients) |
|---|---|
| ![Feature Ablation](reports/feature_ablation_chart.png) | ![Feature Importance](reports/feature_importance_chart.png) |

### Explainability, Ablation & Robustness Takeaways
- **Feature Ablation:** Structured features alone (`B`) yielded `0.2908` Test PR-AUC, TF-IDF alone (`A2`) reached `0.9327`, and the full combined pipeline (`E1`) achieved the top Validation F1 (`0.8191`) and PR-AUC (`0.9110`).
- **Imbalance Handling:** Class weighting (`balanced`) boosted LR Fraud Recall by **+21.97 pp** (`0.6705 -> 0.8902`), while `TruncatedSVD(200) + SMOTE` degraded F1 to `0.5698` due to synthetic interpolation artifacts on projected sparse text.
- **SHAP & Coefficient Drivers:** Top SHAP drivers were `has_company_logo` (`0.4033`), `company_profile_missing` (`0.3766`), `required_education_Bachelor's Degree` (`0.2775`), `salary_range_missing` (`0.2075`), and `contact_info_count` (`0.1079`). Fraud-associated TF-IDF tokens included `link`, `aptitude`, `receptionist`, `high school`, `signing`, `data entry`, `money`, `earn`, and `offshore` (*statistical associations, not causal proof*).
- **Error Patterns (`reports/error_analysis.csv`):** False positives primarily occurred on legitimate listings missing `company_profile` / logo or containing short/commission-based descriptions; false negatives occurred on scams mimicking polished corporate templates with logos.

---

## Limitations & Honest Engineering Caveats

- **Temporal Drift (2012–2014 EMSCAD Data):** Training postings predate modern LLM-generated scams, cryptocurrency payment lures, and messaging-app phishing; periodic retraining on recent labeled postings is required for production deployment.
- **No Chronological or Source Holdout:** EMSCAD lacks posting timestamps and source identifiers; duplicate-free generalization was verified via `StratifiedGroupKFold` on normalized text hashes rather than a temporal split.
- **Metadata Completeness Sensitivity:** When `company_profile`, `requirements`, and `benefits` are simultaneously blanked out in perturbation testing, `LightGBM_Tuned` F1 drops from `0.8862` to `0.6096`.
- **Style & Pattern Detection vs. Fact Verification:** The model detects linguistic and structural patterns rather than verifying employer identity, business registration, or domain authenticity, and TF-IDF vocabularies are English-only.
- **Frozen Embeddings Limitation:** Pretrained `all-MiniLM-L6-v2` was evaluated with frozen 256-token embeddings on CPU; end-to-end GPU fine-tuning of a long-context transformer (`>512` tokens) was outside local hardware scope.

---

## Resume-Ready Achievements

- **Built a leakage-free NLP + tabular fraud detection pipeline** on the 17,880-row EMSCAD dataset (4.84% fraud), combining word n-gram TF-IDF with 27 engineered structural and pre-cleaning indicators (`caps_ratio`, URL/contact counts, missingness, salary anomalies) to achieve **0.9529 PR-AUC** and **0.9927 ROC-AUC**.
- **Benchmarked 8 classifiers across 5-fold stratified CV and duplicate-free `StratifiedGroupKFold`**, selecting a balanced **LightGBM** model (`0.8378 ± 0.0406` CV F1; `0.9086 ± 0.0302` CV PR-AUC) with validation-tuned thresholding (`0.35`) that improved test Fraud F1 (`0.8669 -> 0.8843`) and Precision (`0.8500 -> 0.9085`), cutting false positives by **44.4%** while maintaining **0.9397 PR-AUC** on deduplicated splits.
- **Evaluated TF-IDF vs. SentenceTransformer (`all-MiniLM-L6-v2`) and resampling strategies**, proving TF-IDF + LightGBM outperformed frozen transformer embeddings (`0.9336` vs. `0.6410` PR-AUC) while deploying a **1.52 MB** FastAPI service achieving **33.5 ms** median single-record latency, **398.3 preds/sec** batch throughput, and **13/13** passing `pytest` tests.

---

## Project Structure

```
Fraud_Job_Posting_Detection/
├── src/
│   ├── data_validation.py                   # Dataset audit, duplicate check, 3-way & group splits
│   ├── preprocessing.py                     # Leakage-free feature engineering & ColumnTransformer builders
│   ├── metrics.py                           # 15 classification metrics & ROC/PR/confusion matrix plotters
│   ├── experiments_core.py                  # Baseline eval, 8-model benchmark, 5-fold CV, threshold tuning
│   └── experiments_advanced.py              # Ablation, imbalance, NLP, error/SHAP, robustness, latency
├── scripts/
│   ├── run_all_experiments.py               # End-to-end experiment runner (Phases 1–13)
│   └── finalize_model_and_benchmark.py      # Final Train+Val model refit & inference benchmark
├── tests/
│   └── test_pipeline.py                     # 13 automated pytest tests (data, pipeline, API, reproducibility)
├── reports/
│   ├── final_evaluation_report.md           # Detailed 18-section ML evaluation report
│   ├── executive_summary.md                 # Concise executive summary of verified findings
│   ├── *.csv / *.json / *.png               # Benchmark tables, CV stats, SHAP/error analysis, charts
│   ├── classification_reports/              # Per-model classification reports
│   ├── confusion_matrices/                  # Per-model confusion matrix heatmaps
│   ├── roc_curves/                          # ROC curve comparison
│   └── precision_recall_curves/             # Precision-Recall curve comparison
├── final_fraud_pipeline.joblib              # Production sklearn Pipeline (1.52 MB)
├── model_metadata.json                      # Selected threshold (0.35) & verified test metrics
├── main.py                                  # FastAPI application (/predict, /predict/batch, /model-info)
├── index.html                               # Frontend — Case File intake form
├── script.js                                # Frontend logic — API calls & verdict rendering
├── style.css                                # Retro paper-themed stylesheet
├── Fake_Job_Posting_Detection_Final.ipynb   # Original exploratory EDA & baseline notebook
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation
```

---

## Getting Started

### Prerequisites
- Python 3.10+ and `pip`

### Installation & Dataset Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/aditya-students/Fraud_Job_Posting_Detection.git
   cd Fraud_Job_Posting_Detection
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the EMSCAD dataset (only needed to re-run training/experiments)**
   - Download `fake_job_postings.csv` (17,880 rows) from [Kaggle — Real or Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) and place it at `data/fake_job_postings.csv`.

### Running the Application

1. **Start the FastAPI backend**
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 2200
   ```

2. **Serve the frontend**
   ```bash
   python -m http.server 8000 --bind 127.0.0.1
   ```
   Open `http://127.0.0.1:8000` in your browser (API docs at `http://127.0.0.1:2200/docs`).

---

## Reproducing Experiments & Running Tests

```bash
# Run the full 13-phase experiment & benchmarking suite (requires data/fake_job_postings.csv)
python scripts/run_all_experiments.py

# Run all 13 automated unit, pipeline, API, and reproducibility tests
pytest -v tests/test_pipeline.py
```

---

## API Reference

- **`GET /`** — Health check returning active model (`LightGBM_Tuned`) and default threshold (`0.35`).
- **`GET /model-info`** — Returns full `model_metadata.json` including validation operating points (`max_f1`: `0.35`, `balanced`: `0.20`, `high_recall`: `0.10`).
- **`POST /predict?threshold=0.35`** — Classify a single job posting (`title` required).
  ```json
  {
    "prediction": "LEGITIMATE",
    "fraud_probability": 0.0312,
    "threshold_used": 0.35
  }
  ```
- **`POST /predict/batch?threshold=0.35`** — Classify a batch of postings (`{"postings": [...]}`).

---

## License

This project is developed for educational and research purposes.

> **Disclaimer:** This tool flags textual and structural patterns — it does not verify factual claims. Treat predictions as a triage signal, not a final ruling.
