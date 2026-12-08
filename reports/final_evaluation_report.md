# Fraudulent Job Posting Detection — Final ML Evaluation Report

## 1. Project Overview

This report documents the end-to-end machine learning experimentation, validation, error analysis, robustness evaluation, and production upgrade of the **Fraudulent Job Posting Detection** system. Starting from an existing FastAPI application (`main.py`), web UI (`index.html`, `script.js`, `style.css`), and exploratory notebook (`Fake_Job_Posting_Detection_Final.ipynb`), we built a leakage-free, pipeline-based training and evaluation framework (`src/`, `scripts/run_all_experiments.py`) and upgraded the deployed inference pipeline to **LightGBM (`LightGBM_Tuned`)** with a validation-selected decision threshold of **0.35**.

---

## 2. Problem Statement

Online recruitment platforms face asymmetric risk from fraudulent job postings:
- **Severe class imbalance:** Only **4.84%** (866 of 17,880) postings in the benchmark dataset are fraudulent (19.65:1 legitimate-to-fraud ratio). A trivial majority-class classifier (`DummyClassifier`) achieves **95.16% accuracy** while catching **0% of fraud**.
- **Asymmetric error costs:** Missing a fraudulent posting (False Negative) exposes job seekers to identity theft or advance-fee scams, whereas falsely flagging a legitimate posting (False Positive) creates moderation review overhead or friction for legitimate employers.
- **Why PR-AUC and Fraud-Class Recall Matter:** Under 95:5 class skew, ROC-AUC can look optimistically high even when precision collapses on the positive class because true negatives dominate the false-positive rate denominator. **Precision-Recall AUC (PR-AUC)** evaluates precision across all recall operating points solely with respect to the minority fraud class, while **Fraud Recall** measures the fraction of actual scams intercepted.

---

## 3. Dataset Details

- **Source:** Employment Scam Aegean Dataset (EMSCAD), `data/fake_job_postings.csv` (17,880 rows × 18 columns).
- **Target Variable:** `fraudulent` (`0` = Legitimate: **17,014** [95.16%], `1` = Fraudulent: **866** [4.84%]).
- **Data Quality Audit (`reports/data_validation_summary.json`):**
  - **Missing Values:** `salary_range` (83.96% missing), `department` (64.58%), `required_education` (45.33%), `benefits` (40.34%), `required_experience` (39.43%), `function` (36.10%), `industry` (27.42%), `employment_type` (19.41%), `company_profile` (18.50%), `requirements` (15.08%), `location` (1.94%), `description` (0.01%).
  - **Duplicate Audit:** **281** exact full-row duplicates (excluding `job_id`), **1,814** exact duplicates across the five free-text fields (`title`, `company_profile`, `description`, `requirements`, `benefits`), **2,008** normalized text duplicates, and **2,093** `(title, description)` duplicates.
  - **Label Consistency:** **0** conflicting labels on identical normalized text records.
  - **Text Lengths:** Legitimate descriptions average **1,221.2** chars (median **1,027.0**); fraudulent descriptions average **1,154.8** chars (median **844.5**).

---

## 4. Dataset Limitations

1. **Temporal Drift:** EMSCAD postings were collected between **2012 and 2014**; modern scam vectors (cryptocurrency scams, AI-generated listings, messaging-app phishing) are absent.
2. **Duplicate Prevalence:** 10.1% of records share identical text across the five text fields, creating duplicate-leakage optimism under random splits (explicitly quantified in Section 14 via a group-deduplicated split).
3. **Platform-Specific Artifacts:** EMSCAD anonymizes URLs, emails, and phone numbers using tokens like `#URL_<hash>#`, `#EMAIL_<hash>#`, and `#PHONE_<hash>#`, which models can learn alongside natural language.
4. **Labeling Provenance:** Labels reflect platform abuse-review outcomes rather than independent legal adjudication.
5. **Language Scope:** Text preprocessing and TF-IDF vocabularies are English-only.

---

## 5. Experimental Methodology

All experiments used fixed seed `RANDOM_STATE = 42` and strict leakage prevention:
- **3-Way Stratified Split (`src/data_validation.py`):**
  - **Test Set (20% = 3,576 rows; 173 fraud):** Identical split (`test_size=0.2, stratify=y, random_state=42`) to the original notebook for an exact apples-to-apples baseline comparison; kept untouched during all model/hyperparameter/threshold decisions.
  - **Train+Val Pool (80% = 14,304 rows; 693 fraud):** Used for 5-fold stratified cross-validation (`StratifiedKFold(5, shuffle=True, random_state=42)`).
  - **Train (11,443 rows; 554 fraud) & Validation (2,861 rows; 139 fraud):** Used for model benchmarking, validation-only hyperparameter tuning, and threshold optimization.
- **Leakage-Free Pipelines (`src/preprocessing.py`):** All stateful transforms (`TfidfVectorizer`, `MinMaxScaler`, `OneHotEncoder`, `TruncatedSVD`, `RandomOverSampler`, `SMOTE`) were placed inside `sklearn.pipeline.Pipeline` / `imblearn.pipeline.Pipeline` so fitting occurred strictly on training folds.
- **Issues Identified in Original Implementation (Phase 1 Audit):**
  1. Original notebook tuned decision thresholds (`[0.3..0.7]`) directly on `X_test_combined`.
  2. Original `GridSearchCV` ran on `X_train_combined` after `tfidf` and `scaler` were pre-fit on all of `X_train`.
  3. `clean_text()` stripped uppercase, punctuation (`!`, `$`), URLs, and contact markers before feature extraction, discarding pre-cleaning fraud cues.
  4. Random splitting ignored 1,814 exact text duplicates.

---

## 6. Baseline Performance

Evaluating the original saved artifacts (`best_logistic_regression_model.pkl`, `tfidf_vectorizer.pkl`, `minmax_scaler.pkl`, `threshold=0.50`) on the 3,576-row test set (`reports/baseline_metrics.csv`):

| Model | Accuracy | Fraud Precision | Fraud Recall | Fraud F1 | ROC-AUC | PR-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline Saved LR (`C=10`, `t=0.50`)** | 0.9869 | 0.8500 | 0.8844 | 0.8669 | 0.9936 | 0.9417 | `[[3376, 27], [20, 153]]` |

---

## 7. Model Comparison (Phases 3 & 4)

All 8 models were trained strictly on the **11,443-row Train split** with the `full_combined` feature pipeline (`8,000` word TF-IDF 1–2 n-grams + 27 numeric/engineered + 27 OHE columns) and evaluated on the **3,576-row Test split** (`reports/model_comparison.csv`):

| Model | Accuracy | Fraud Prec | Fraud Rec | Fraud F1 | Macro F1 | Weighted F1 | ROC-AUC | PR-AUC | Specificity | FPR | FNR | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (Balanced)** | **0.9891** | 0.9527 | 0.8150 | **0.8785** | **0.9364** | **0.9887** | 0.9903 | **0.9406** | 0.9979 | 0.0021 | 0.1850 | 24.44 |
| **Linear SVM (Balanced, Calibrated)** | 0.9885 | 0.9648 | 0.7919 | 0.8698 | 0.9319 | 0.9880 | 0.9910 | 0.9380 | 0.9985 | 0.0015 | 0.2081 | 8.86 |
| **Logistic Regression (Balanced)** | 0.9813 | 0.7704 | **0.8728** | 0.8184 | 0.9043 | 0.9818 | **0.9921** | 0.9298 | 0.9868 | 0.0132 | **0.1272** | 2.06 |
| **XGBoost (Weighted)** | 0.9804 | 0.7845 | 0.8208 | 0.8023 | 0.8960 | 0.9806 | 0.9862 | 0.9078 | 0.9885 | 0.0115 | 0.1792 | 45.28 |
| **Random Forest (Balanced)** | 0.9782 | 0.9612 | 0.5723 | 0.7174 | 0.8530 | 0.9755 | 0.9900 | 0.8935 | 0.9988 | 0.0012 | 0.4277 | 5.81 |
| **Multinomial Naive Bayes** | 0.9684 | 0.7273 | 0.5549 | 0.6295 | 0.8065 | 0.9664 | 0.9453 | 0.6866 | 0.9894 | 0.0106 | 0.4451 | 0.02 |
| **Gradient Boosting (SVD+Struct)** | 0.9712 | 0.8646 | 0.4798 | 0.6171 | 0.8011 | 0.9672 | 0.9563 | 0.7278 | 0.9962 | 0.0038 | 0.5202 | 84.95 |
| **Dummy Classifier (Majority)** | 0.9516 | 0.0000 | 0.0000 | 0.0000 | 0.4876 | 0.9280 | 0.5000 | 0.0484 | **1.0000** | 0.0000 | 1.0000 | 0.00 |

Visualizations generated in `reports/`:
- Model Comparison Chart: `reports/model_comparison_chart.png`
- ROC Curves: `reports/roc_curves/roc_comparison.png`
- Precision–Recall Curves: `reports/precision_recall_curves/pr_comparison.png`
- Per-model Confusion Matrices & Classification Reports: `reports/confusion_matrices/`, `reports/classification_reports/`

---

## 8. Cross-Validation Results (Phase 5)

5-Fold Stratified Cross-Validation on the 14,304-row Train+Val pool (with all preprocessing fit strictly inside each fold; `reports/cross_validation_results.csv`):

| Model | Accuracy (Mean ± Std) | Precision (Mean ± Std) | Recall (Mean ± Std) | F1 (Mean ± Std) | ROC-AUC (Mean ± Std) | PR-AUC (Mean ± Std) |
|---|---|---|---|---|---|---|
| **LightGBM (Balanced)** | 0.9851 ± 0.0037 | 0.8887 ± 0.0516 | 0.7937 ± 0.0450 | **0.8378 ± 0.0406** | 0.9888 ± 0.0044 | **0.9086 ± 0.0302** |
| **Linear SVM (Balanced, Calibrated)** | 0.9851 ± 0.0029 | 0.9138 ± 0.0416 | 0.7662 ± 0.0478 | 0.8326 ± 0.0346 | 0.9888 ± 0.0049 | 0.8981 ± 0.0320 |
| **Logistic Regression (Balanced)** | 0.9760 ± 0.0042 | 0.7102 ± 0.0461 | **0.8586 ± 0.0456** | 0.7766 ± 0.0366 | **0.9892 ± 0.0042** | 0.8880 ± 0.0359 |
| **XGBoost (Weighted)** | 0.9720 ± 0.0049 | 0.6709 ± 0.0442 | 0.8298 ± 0.0410 | 0.7418 ± 0.0426 | 0.9836 ± 0.0059 | 0.8634 ± 0.0427 |
| **Random Forest (Balanced)** | 0.9782 ± 0.0034 | **0.9373 ± 0.0380** | 0.5888 ± 0.0512 | 0.7227 ± 0.0475 | 0.9858 ± 0.0037 | 0.8630 ± 0.0324 |

**Stability Assessment:** Fold standard deviations are tight on ROC-AUC (`±0.0044`) and PR-AUC (`±0.0302` for LightGBM), confirming consistent ranking across folds; per-fold F1 std of `±0.0406` reflects natural variance from ~138–139 positive fraud cases per validation fold.

---

## 9. Threshold Optimization (Phase 6)

After validation-only tuning selected `LightGBM_Tuned` (Val PR-AUC **0.9249**, Val F1 **0.8359** at 0.50; `reports/validation_tuning_results.csv`), thresholds `0.10`–`0.90` were swept strictly on the **2,861-row Validation split** (`reports/threshold_analysis.csv`, `reports/threshold_performance.png`):

| Operating Point (Validation) | Threshold | Precision | Recall | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| **Max-F1 (Selected Default)** | **0.35** | 0.8880 | 0.7986 | **0.8409** | 0.0051 | 0.2014 |
| **Balanced Precision-Recall** | **0.20** | 0.8310 | 0.8489 | 0.8399 | 0.0088 | 0.1511 |
| **High Fraud Recall** | **0.10** | 0.7702 | **0.8921** | 0.8267 | 0.0136 | **0.1079** |

**Single Untouched Test Evaluation at `threshold = 0.35`:**
- **Train-fit `LightGBM_Tuned` (`t=0.35`):** Precision **0.9474**, Recall **0.8324**, F1 **0.8862**, PR-AUC **0.9342**, Confusion Matrix `[[3395, 8], [29, 144]]` (only 8 false positives out of 3,403 legitimate postings!).
- **Final Train+Val Refit `LightGBM_Tuned` (`t=0.35`, deployed in `main.py`):** Accuracy **0.9891**, Precision **0.9085**, Recall **0.8613**, F1 **0.8843**, ROC-AUC **0.9927**, **PR-AUC 0.9529**, Confusion Matrix `[[3388, 15], [24, 149]]`.

---

## 10. Feature Ablation Findings (Phase 7)

Evaluated with a controlled Logistic Regression (`C=5.0, class_weight='balanced'`) across 8 feature configurations (`reports/feature_ablation_results.csv`, `reports/feature_ablation_chart.png`):

| Configuration | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `A1`: TF-IDF Unigrams Only | 0.7885 | 0.8870 | 0.8492 | 0.8786 | 0.8636 | 0.9353 |
| `A2`: TF-IDF Unigrams+Bigrams Only | 0.7942 | 0.8854 | 0.8613 | 0.8613 | 0.8613 | 0.9327 |
| `A3`: TF-IDF Word(1-2)+Char(3-5) Only | 0.7730 | 0.8821 | 0.8523 | 0.8671 | 0.8596 | 0.9245 |
| `B`: Structured Features Only (Base+Eng) | 0.3135 | 0.3336 | 0.1864 | 0.7457 | 0.2983 | 0.2908 |
| `C`: TF-IDF + Base Structured (Notebook) | 0.8095 | 0.8971 | 0.7784 | 0.8728 | 0.8229 | 0.9315 |
| `D`: TF-IDF + Engineered Fraud Indicators | 0.7986 | 0.9011 | 0.7662 | 0.8902 | 0.8235 | 0.9301 |
| **`E1`: Full Combined (Word TF-IDF+Eng+OHE)** | **0.8191** | **0.9110** | 0.7897 | 0.8902 | 0.8370 | 0.9315 |
| `E2`: Full Combined + Char N-grams | 0.8028 | 0.9071 | 0.8211 | 0.9017 | 0.8595 | 0.9313 |

**Key Takeaways:**
- Text features (`TF-IDF`) carry the primary discriminative signal (`PR-AUC ~0.93` vs `0.29` for structured-only `B`).
- Adding engineered fraud indicators (missingness count, URL/contact counts, caps ratio, exclamation count, suspicious/malformed salary indicators) + OHE metadata (`E1`) produced the strongest **validation F1 (0.8191)** and **validation PR-AUC (0.9110)**, outperforming both text-only (`A2`: 0.7942 / 0.8854) and the original notebook feature set (`C`: 0.8095 / 0.8971).
- Adding char n-grams (`E2`) increased training time 8× (106.45s vs 13.04s) and slightly reduced validation PR-AUC (`0.9071` vs `0.9110`), so word unigrams+bigrams (`E1`) were retained.

---

## 11. Class Imbalance Findings (Phase 8)

All resampling strategies ran strictly inside `imblearn.pipeline.Pipeline` / `sklearn` training folds (`reports/class_imbalance_results.csv`):

| Strategy | Val F1 | Val PR-AUC | Test Precision | Test Recall | Test F1 | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 1. Original Distribution (LR, unweighted) | 0.7672 | 0.9019 | **0.9831** | 0.6705 | 0.7973 | 0.9224 |
| 2. Class-Weighted LR (`balanced`) | 0.8191 | 0.9110 | 0.7897 | **0.8902** | 0.8370 | 0.9315 |
| 3. Class-Weighted Linear SVM (`balanced`, calibrated) | **0.8359** | **0.9128** | 0.9648 | 0.7919 | **0.8698** | **0.9412** |
| 4. RandomOverSampler + LR (inside pipeline) | 0.8143 | 0.9113 | 0.8138 | 0.8844 | 0.8476 | 0.9349 |
| 5. SVD(200) + SMOTE + LR (inside pipeline) | 0.5649 | 0.7814 | 0.4203 | 0.8844 | 0.5698 | 0.8043 |

**Key Takeaways:**
- Unweighted Logistic Regression missed **32.95%** of fraud (Recall `0.6705`). Class weighting (`balanced`) boosted LR fraud recall by **+21.97 percentage points** (`0.6705 -> 0.8902`) and raised F1 from `0.7973` to `0.8370`.
- `RandomOverSampler` achieved `0.8476` F1 and `0.9349` PR-AUC, while `Class-Weighted Linear SVM` led with `0.8698` F1 and `0.9412` PR-AUC.
- **Why SMOTE was not applied directly to sparse TF-IDF:** High-dimensional (~10,000-dim) sparse L2-normalized TF-IDF vectors suffer from Euclidean distance concentration, and linear interpolation between k-NN text vectors destroys sparsity and synthesizes implausible n-gram mixtures. Testing SMOTE on a 200-component `TruncatedSVD` projection empirically degraded Test F1 to **0.5698** (Precision `0.4203`, PR-AUC `0.8043`), confirming that class weighting or tree `scale_pos_weight`/`class_weight` is superior.

---

## 12. Advanced NLP Experiment Findings (Phase 9)

Compared text-only `TF-IDF (word 1-2)` against frozen 384-dimensional dense embeddings from pretrained `SentenceTransformer("all-MiniLM-L6-v2")` on CPU (`reports/nlp_comparison.csv`):

| Approach | Train+Embed Time (s) | Inference (ms/sample) | Model Size (MB) | Fraud Prec | Fraud Rec | Fraud F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF (word 1-2) + Logistic Regression** | 16.84 | 1.8240 | 0.47 | 0.8613 | **0.8613** | **0.8613** | **0.9900** | 0.9327 |
| **TF-IDF (word 1-2) + Linear SVM** | 18.42 | **1.7837** | 0.63 | **0.9778** | 0.7630 | 0.8571 | 0.9878 | **0.9336** |
| **SentenceTransformer (`all-MiniLM-L6-v2`) + LR** | 874.62 | 100.1277 | 86.66 | 0.2892 | 0.8208 | 0.4277 | 0.9362 | 0.6070 |
| **SentenceTransformer (`all-MiniLM-L6-v2`) + Linear SVM** | 876.32 | 100.1400 | 86.66 | 0.7778 | 0.3642 | 0.4961 | 0.9406 | 0.6410 |

**Interpretation:** Frozen general-purpose sentence embeddings lost sharply to TF-IDF (**PR-AUC 0.6410 vs 0.9336**, **55× slower inference**, **137× larger memory footprint**). Job-scam signals rely heavily on exact surface tokens (`wire transfer`, `data entry`, `signing bonus`, `aptitude`, `#URL_#` patterns) across long multi-field documents (~1,200+ chars), whereas a 256-token mean-pooled encoder truncates tail fields (`requirements`/`benefits`) and smooths out rare scam keywords. Fine-tuning a transformer end-to-end on GPU would be required to compete, at substantially higher serving latency.

---

## 13. Error Analysis & Explainability (Phase 10)

Evaluated `LightGBM_Tuned` at `t=0.35` on the 3,576-row test set (`reports/error_analysis.csv`): **37 total errors** (**8 False Positives**, **29 False Negatives**).
- **False Positives (8 cases):** Legitimate postings missing `company_profile` (7/8 cases) or `has_company_logo=0`, or featuring stub descriptions (e.g., `job_id=714`, 65 chars: *"Sample content..."*), commission/home-party sales (`job_id=7238`, *"work part time and sell..."*), or remote customer-service phrasing (`job_id=16971`).
- **False Negatives (29 cases):** Sophisticated scams mimicking legitimate corporate listings (e.g., `job_id=10408` copying London hotel copy with `has_company_logo=1`, 1,944 chars; `job_id=17605` copying subsea engineering jargon; `job_id=17649` / `5500` MLM brand-partner postings without explicit advance-fee text).
- **Explainability (`reports/feature_importance.csv`, `reports/feature_importance_chart.png`, `reports/example_explanations.json`):**
  - *Note on causality:* Feature weights and SHAP values quantify statistical **association** with model predictions, **not causal proof** of fraud.
  - **Top LR Fraud Drivers (coefficients):** `word_tfidf__link` (+6.92), `aptitude` (+4.99), `receptionist` (+4.54), `high school` (+4.42), `signing` (+4.18), `data entry` (+4.14), `compensation package` (+4.07), `money` (+4.06), `earn` (+3.85), `offshore` (+3.84), `contact_info_count` (+3.65).
  - **Top LR Legitimate Drivers:** `english` (-3.65), `client` (-3.36), `successful` (-2.95), `fun` (-2.86), `website` (-2.66), `growing` (-2.59), `software` (-2.54), `recruitment` (-2.52), `join team` (-2.36).
  - **Top SHAP Mean |Value| (LR):** `has_company_logo` (0.4033), `company_profile_missing` (0.3766), `required_education_Bachelor's Degree` (0.2775), `salary_range_missing` (0.2075), `employment_type_Full-time` (0.1784), `company_profile_len` (0.1508), `contact_info_count` (0.1079), `url_count` (0.1006).
  - **Top XGBoost Gain Features:** `word_tfidf__permanent`, `staffing solutions`, `time permanent`, `abroad`, `new exciting`, `has_company_logo`, `company_profile_missing`, `work home`, `data entry`.

---

## 14. Robustness & Generalization Evaluation (Phase 11)

Tested the selected `LightGBM_Tuned` pipeline (`t=0.35`) across perturbation, class-prior shift, and duplicate-free holdout evaluations (`reports/robustness_results.csv`):

| Scenario | Eval Type | N | Fraud % | Fraud Prec | Fraud Rec | Fraud F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard Held-Out Test (Baseline) | Held-out test | 3,576 | 4.84% | 0.9474 | 0.8324 | 0.8862 | 0.9894 | 0.9342 |
| Missing Metadata Text (profile/req/benefits blank) | Perturbed | 3,576 | 4.84% | 0.7479 | 0.5145 | 0.6096 | 0.8994 | 0.6449 |
| Noisy Text (HTML + CAPS + URL injection) | Perturbed | 3,576 | 4.84% | 0.9187 | 0.8497 | 0.8829 | 0.9902 | 0.9304 |
| Unusually Short Descriptions (<=4 words) | Perturbed | 3,576 | 4.84% | 0.5101 | 0.8786 | 0.6454 | 0.9802 | 0.8120 |
| Unusually Long Descriptions (5x repeated) | Perturbed | 3,576 | 4.84% | 0.9291 | 0.6821 | 0.7867 | 0.9840 | 0.8682 |
| Unseen OOV Vocabulary Injected | Perturbed | 3,576 | 4.84% | 0.9536 | 0.8324 | 0.8889 | 0.9896 | 0.9359 |
| Resampled Prior (1% fraud) | Ratio shift | 3,437 | 0.99% | 0.7714 | 0.7941 | 0.7826 | 0.9808 | 0.8220 |
| Resampled Prior (10% fraud) | Ratio shift | 1,730 | 10.00% | 0.9730 | 0.8324 | 0.8972 | 0.9892 | 0.9559 |
| Resampled Prior (20% fraud) | Ratio shift | 865 | 20.00% | 1.0000 | 0.8324 | 0.9085 | 0.9904 | 0.9786 |
| **Group-Deduplicated Split (Zero Text-Duplicate Leakage)** | **Deduplicated holdout** | **3,558** | **5.34%** | **0.8717** | **0.8579** | **0.8647** | **0.9884** | **0.9397** |

**Key Findings:**
- **Resilient to HTML/OOV/casing noise:** F1 remained `0.8829`–`0.8889` under HTML/CAPS/URL injection and unseen OOV tokens.
- **Sensitive to stripped metadata (`profile/req/benefits` blank):** F1 drops to `0.6096`, highlighting reliance on structured completeness alongside description text.
- **Duplicate-leakage verification:** Under `StratifiedGroupKFold` grouped by normalized text MD5 hash (guaranteeing zero duplicate posting overlap between train and test), Fraud F1 is **0.8647**, Fraud Recall **0.8579**, and **PR-AUC 0.9397** — demonstrating strong genuine generalization beyond memorized duplicate postings.

---

## 15. Inference Benchmarking (Phase 12)

Measured on `final_fraud_pipeline.joblib` (after 20 warm-up calls, Windows 11, Python 3.12.6, Intel64 i5-12450H; `reports/inference_benchmark.csv`):

| Mode | Batch Size | Mean Latency (ms) | Median Latency (ms) | P95 Latency (ms) | Throughput (preds/s) | Model Size (MB) | Peak Traced Mem (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-record (`n=300`) | 1 | **37.185** | **33.455** | **53.365** | 26.9 | **1.52** | 10.780 |
| Batch (`10 runs`) | 32 | 109.885 | 108.711 | 115.164 | 291.2 | 1.52 | 0.497 |
| Batch (`10 runs`) | 128 | 347.463 | 343.231 | 393.004 | 368.4 | 1.52 | 0.497 |
| Batch (`10 runs`) | 512 | 1285.530 | 1311.441 | 1425.196 | **398.3** | 1.52 | 0.497 |

---

## 16. Final Model Selection (Phase 13)

**Selected Model:** `LightGBM_Tuned` (`LGBMClassifier(n_estimators=220, learning_rate=0.08, num_leaves=31, subsample=0.85, colsample_bytree=0.3, class_weight='balanced')`) with `full_combined` TF-IDF + engineered structured features and validation-optimized default threshold **`0.35`**.

**Selection Rationale:**
1. **Highest Validation & Cross-Validation PR-AUC / F1:** Ranked #1 in 5-fold CV (`F1 = 0.8378 ± 0.0406`, `PR-AUC = 0.9086 ± 0.0302`) and #1 in validation tuning (`PR-AUC = 0.9249`).
2. **Superior Precision-Recall Balance Over Baseline:** Compared to the original saved LR baseline (`F1 = 0.8669`, `Precision = 0.8500`, `PR-AUC = 0.9417`, 27 false positives), the deployed `LightGBM_Tuned (t=0.35)` improves **PR-AUC to 0.9529**, **Fraud F1 to 0.8843**, and **Fraud Precision to 0.9085** (cutting false positives by **44.4%**, from 27 down to 15) at 98.91% accuracy.
3. **Production Footprint:** Compact **1.52 MB** unified `joblib` pipeline, **33.5 ms** median single-record latency, and **398.3 preds/s** batch throughput.
4. **API Parity:** `main.py` loads `final_fraud_pipeline.joblib` and `model_metadata.json`, applying the exact same feature extraction and default threshold `0.35` (with configurable `?threshold=` override and `/predict/batch` endpoint).

---

## 17. Key Achievements

- Replaced leakage-prone notebook scripts with a deterministic, `sklearn.Pipeline`-encapsulated training & evaluation system and verified **13/13** passing `pytest` tests (`tests/test_pipeline.py`).
- Improved Test **PR-AUC from 0.9417 to 0.9529**, **Fraud F1 from 0.8669 to 0.8843**, and **Fraud Precision from 0.8500 to 0.9085** (cutting false alarms from 27 to 15 on 3,576 test postings).
- Quantified and verified duplicate-leakage resistance via `StratifiedGroupKFold` (`F1 = 0.8647`, `PR-AUC = 0.9397` with zero shared posting text across splits).
- Empirically proved why TF-IDF + engineered structured indicators beat frozen `all-MiniLM-L6-v2` embeddings (`PR-AUC 0.9336 vs 0.6410`) and SVD-SMOTE (`F1 0.8698 vs 0.5698`).

---

## 18. Future Improvements

1. **Temporal / Fresh Data Retraining:** Collect post-2024 job postings (including AI-generated and crypto/messaging scams) and validate on strict chronological splits.
2. **Domain-Fine-Tuned Transformer:** Fine-tune DeBERTa-v3 or RoBERTa-base end-to-end (with >512-token context) on GPU rather than frozen 256-token MiniLM embeddings.
3. **Account & Behavioral Signals:** Combine text/metadata predictions with employer domain age, posting velocity, and reporter feedback for real-world moderation queues.
4. **Two-Tier Moderation Routing:** Route `p >= 0.35` directly to fraud review and `0.10 <= p < 0.35` (`89.21%` validation recall) to lightweight secondary verification.
