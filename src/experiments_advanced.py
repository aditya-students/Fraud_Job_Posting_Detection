"""Advanced ML experiments: Phases 7-12 (Ablation, Imbalance, NLP, Error/SHAP, Robustness, Latency)."""

from pathlib import Path
import json
import os
import time
import tracemalloc
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE

from src.data_validation import RANDOM_STATE, get_group_deduplicated_splits
from src.preprocessing import build_column_transformer, build_feature_transformer, get_feature_names_from_pipeline
from src.metrics import compute_all_metrics


def _get_scores(estimator, X):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return estimator.predict(X)


def run_feature_ablation(df_train_ext: pd.DataFrame, df_val_ext: pd.DataFrame, df_test_ext: pd.DataFrame, y_train, y_val, y_test, reports_dir: Path) -> pd.DataFrame:
    """Phase 7: Compare feature configurations A-E and text n-gram / char-level variants."""
    configs = [
        ("A1: TF-IDF Unigrams Only", dict(mode="tfidf_only", ngram_range=(1, 1), max_features=10000, use_char_ngrams=False)),
        ("A2: TF-IDF Unigrams+Bigrams Only", dict(mode="tfidf_only", ngram_range=(1, 2), max_features=10000, use_char_ngrams=False)),
        ("A3: TF-IDF Word(1-2)+Char(3-5) Only", dict(mode="tfidf_only", ngram_range=(1, 2), max_features=10000, use_char_ngrams=True)),
        ("B: Structured Features Only (Base+Eng)", dict(mode="structured_only", ngram_range=(1, 2), max_features=10000, use_char_ngrams=False)),
        ("C: TF-IDF + Base Structured (Notebook)", dict(mode="tfidf_plus_base_struct", ngram_range=(1, 2), max_features=8000, use_char_ngrams=False)),
        ("D: TF-IDF + Engineered Fraud Indicators", dict(mode="text_plus_fraud_indicators", ngram_range=(1, 2), max_features=10000, use_char_ngrams=False)),
        ("E1: Full Combined (Word TF-IDF+Eng+OHE)", dict(mode="full_combined", ngram_range=(1, 2), max_features=10000, use_char_ngrams=False)),
        ("E2: Full Combined + Char N-grams", dict(mode="full_combined", ngram_range=(1, 2), max_features=10000, use_char_ngrams=True)),
    ]

    rows = []
    for label, kwargs in configs:
        pipe = Pipeline([
            ("features", build_column_transformer(**kwargs, scaler_type="minmax")),
            ("clf", LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE)),
        ])
        t0 = time.perf_counter()
        pipe.fit(df_train_ext, y_train)
        fit_t = time.perf_counter() - t0

        val_m = compute_all_metrics(y_val, pipe.predict(df_val_ext), _get_scores(pipe, df_val_ext), model_name=label)
        test_m = compute_all_metrics(y_test, pipe.predict(df_test_ext), _get_scores(pipe, df_test_ext), model_name=label)
        rows.append({
            "config": label,
            "val_fraud_f1": val_m["fraud_f1"],
            "val_pr_auc": val_m["pr_auc"],
            "test_accuracy": test_m["accuracy"],
            "test_fraud_precision": test_m["fraud_precision"],
            "test_fraud_recall": test_m["fraud_recall"],
            "test_fraud_f1": test_m["fraud_f1"],
            "test_roc_auc": test_m["roc_auc"],
            "test_pr_auc": test_m["pr_auc"],
            "train_time_sec": round(fit_t, 2),
        })
        print(f"  [Ablation] {label}: Val F1={val_m['fraud_f1']:.4f} | Test F1={test_m['fraud_f1']:.4f}, PR-AUC={test_m['pr_auc']:.4f}")

    df_abl = pd.DataFrame(rows)
    df_abl.to_csv(reports_dir / "feature_ablation_results.csv", index=False)

    # Chart
    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = df_abl.set_index("config")[["test_fraud_precision", "test_fraud_recall", "test_fraud_f1", "test_pr_auc"]]
    plot_df.plot(kind="barh", ax=ax, width=0.75)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score (Test Set)")
    ax.set_title("Feature Engineering & Ablation Comparison (Logistic Regression, C=5)", fontweight="bold")
    ax.legend(["Fraud Precision", "Fraud Recall", "Fraud F1", "PR-AUC"], loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(reports_dir / "feature_ablation_chart.png", dpi=180)
    plt.close(fig)

    return df_abl


def run_class_imbalance_experiments(df_train_ext: pd.DataFrame, df_val_ext: pd.DataFrame, df_test_ext: pd.DataFrame, y_train, y_val, y_test, reports_dir: Path) -> pd.DataFrame:
    """
    Phase 8: Compare original distribution, class weighting, RandomOverSampler, and SVD-SMOTE
    strictly inside imblearn/sklearn training pipelines (zero leakage).
    """
    col_tx = build_column_transformer("full_combined", max_features=10000)
    X_tr = col_tx.fit_transform(df_train_ext)
    X_va = col_tx.transform(df_val_ext)
    X_te = col_tx.transform(df_test_ext)

    strategies = [
        (
            "1. Original Distribution (LR, unweighted)",
            LogisticRegression(C=5.0, max_iter=2000, class_weight=None, solver="liblinear", random_state=RANDOM_STATE),
        ),
        (
            "2. Class-Weighted LR (balanced)",
            LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE),
        ),
        (
            "3. Class-Weighted Linear SVM (balanced, calibrated)",
            CalibratedClassifierCV(
                LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE),
                cv=3,
                method="sigmoid",
            ),
        ),
        (
            "4. RandomOverSampler + LR (inside pipeline)",
            ImbPipeline([
                ("ros", RandomOverSampler(random_state=RANDOM_STATE)),
                ("clf", LogisticRegression(C=5.0, max_iter=2000, solver="liblinear", random_state=RANDOM_STATE)),
            ]),
        ),
        (
            "5. SVD(200) + SMOTE + LR (inside pipeline)",
            ImbPipeline([
                ("svd", TruncatedSVD(n_components=200, random_state=RANDOM_STATE)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("clf", LogisticRegression(C=5.0, max_iter=2000, solver="liblinear", random_state=RANDOM_STATE)),
            ]),
        ),
    ]

    rows = []
    for name, clf in strategies:
        t0 = time.perf_counter()
        clf.fit(X_tr, y_train)
        fit_t = time.perf_counter() - t0
        val_m = compute_all_metrics(y_val, clf.predict(X_va), _get_scores(clf, X_va), model_name=name)
        test_m = compute_all_metrics(y_test, clf.predict(X_te), _get_scores(clf, X_te), model_name=name)
        rows.append({
            "strategy": name,
            "val_fraud_f1": val_m["fraud_f1"],
            "val_pr_auc": val_m["pr_auc"],
            "test_accuracy": test_m["accuracy"],
            "test_fraud_precision": test_m["fraud_precision"],
            "test_fraud_recall": test_m["fraud_recall"],
            "test_fraud_f1": test_m["fraud_f1"],
            "test_roc_auc": test_m["roc_auc"],
            "test_pr_auc": test_m["pr_auc"],
            "train_time_sec": round(fit_t, 2),
        })
        print(f"  [Imbalance] {name}: Test F1={test_m['fraud_f1']:.4f}, Recall={test_m['fraud_recall']:.4f}, PR-AUC={test_m['pr_auc']:.4f}")

    df_imb = pd.DataFrame(rows)
    df_imb.to_csv(reports_dir / "class_imbalance_results.csv", index=False)
    return df_imb


def run_nlp_comparison(df_train: pd.DataFrame, df_train_ext: pd.DataFrame, df_test: pd.DataFrame, df_test_ext: pd.DataFrame, y_train, y_test, reports_dir: Path) -> pd.DataFrame:
    """
    Phase 9: Compare TF-IDF + LR / Linear SVM against pretrained Sentence Transformer
    (all-MiniLM-L6-v2) embeddings + LR / Linear SVM.
    """
    from src.data_validation import TEXT_FIELDS

    rows = []

    # 1 & 2: TF-IDF baselines (text-only for fair NLP representation comparison)
    for name, clf in [
        ("TF-IDF (word 1-2) + Logistic Regression", LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE)),
        ("TF-IDF (word 1-2) + Linear SVM", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), cv=3)),
    ]:
        pipe = Pipeline([
            ("features", build_column_transformer("tfidf_only", max_features=10000)),
            ("clf", clf),
        ])
        t0 = time.perf_counter()
        pipe.fit(df_train_ext, y_train)
        train_t = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(df_test_ext)
        y_score = _get_scores(pipe, df_test_ext)
        inf_ms_per_sample = (time.perf_counter() - t1) * 1000.0 / len(df_test)

        tmp_path = reports_dir / "_tmp_nlp_model.joblib"
        joblib.dump(pipe, tmp_path)
        size_mb = os.path.getsize(tmp_path) / (1024 * 1024)
        tmp_path.unlink(missing_ok=True)

        m = compute_all_metrics(y_test, y_pred, y_score, model_name=name)
        rows.append({
            "approach": name,
            "train_plus_embed_time_sec": round(train_t, 2),
            "test_inference_ms_per_sample": round(inf_ms_per_sample, 4),
            "model_size_mb": round(size_mb, 2),
            "fraud_precision": m["fraud_precision"],
            "fraud_recall": m["fraud_recall"],
            "fraud_f1": m["fraud_f1"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "status": "completed",
        })

    # 3 & 4: Pretrained SentenceTransformer (all-MiniLM-L6-v2)
    try:
        from sentence_transformers import SentenceTransformer

        def _prep_text(df_sub):
            return (
                df_sub[TEXT_FIELDS]
                .fillna("")
                .agg(" ".join, axis=1)
                .apply(lambda s: s[:1500])  # fast truncation covering title + profile + core description
                .tolist()
            )

        print("  [NLP] Encoding train/test texts with SentenceTransformer (all-MiniLM-L6-v2)...")
        st_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        t_enc0 = time.perf_counter()
        emb_train = st_model.encode(_prep_text(df_train), batch_size=128, show_progress_bar=False, normalize_embeddings=True)
        enc_train_t = time.perf_counter() - t_enc0
        print(f"  [NLP] Encoded {len(df_train)} train docs in {enc_train_t:.1f}s")

        t_enc1 = time.perf_counter()
        emb_test = st_model.encode(_prep_text(df_test), batch_size=128, show_progress_bar=False, normalize_embeddings=True)
        enc_test_ms = (time.perf_counter() - t_enc1) * 1000.0 / len(df_test)

        param_bytes = sum(p.numel() * p.element_size() for p in st_model.parameters())
        buf_bytes = sum(b.numel() * b.element_size() for b in st_model.buffers())

        for name, clf in [
            ("SentenceTransformer (all-MiniLM-L6-v2) + Logistic Regression", LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE)),
            ("SentenceTransformer (all-MiniLM-L6-v2) + Linear SVM", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), cv=3)),
        ]:
            t_fit = time.perf_counter()
            clf.fit(emb_train, y_train)
            fit_t = time.perf_counter() - t_fit

            tmp_clf = reports_dir / "_tmp_st_clf.joblib"
            joblib.dump(clf, tmp_clf)
            clf_bytes = os.path.getsize(tmp_clf)
            tmp_clf.unlink(missing_ok=True)
            total_size_mb = (param_bytes + buf_bytes + clf_bytes) / (1024 * 1024)

            t_pred = time.perf_counter()
            y_pred = clf.predict(emb_test)
            y_score = _get_scores(clf, emb_test)
            head_ms = (time.perf_counter() - t_pred) * 1000.0 / len(df_test)

            m = compute_all_metrics(y_test, y_pred, y_score, model_name=name)
            rows.append({
                "approach": name,
                "train_plus_embed_time_sec": round(enc_train_t + fit_t, 2),
                "test_inference_ms_per_sample": round(enc_test_ms + head_ms, 4),
                "model_size_mb": round(total_size_mb, 2),
                "fraud_precision": m["fraud_precision"],
                "fraud_recall": m["fraud_recall"],
                "fraud_f1": m["fraud_f1"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "status": "completed",
            })
            print(f"  [NLP] {name}: F1={m['fraud_f1']:.4f}, Recall={m['fraud_recall']:.4f}, PR-AUC={m['pr_auc']:.4f}")
    except Exception as exc:
        print(f"  [NLP] SentenceTransformer skipped due to runtime error: {exc}")
        rows.append({
            "approach": "SentenceTransformer (all-MiniLM-L6-v2) — Skipped",
            "train_plus_embed_time_sec": np.nan,
            "test_inference_ms_per_sample": np.nan,
            "model_size_mb": np.nan,
            "fraud_precision": np.nan,
            "fraud_recall": np.nan,
            "fraud_f1": np.nan,
            "roc_auc": np.nan,
            "pr_auc": np.nan,
            "status": f"skipped: {exc}",
        })

    df_nlp = pd.DataFrame(rows)
    df_nlp.to_csv(reports_dir / "nlp_comparison.csv", index=False)
    return df_nlp


def _unpack_feature_model(obj):
    """Support either a full Pipeline(feat->clf) or a (ColumnTransformer, clf) pair."""
    if isinstance(obj, tuple):
        return obj[0], obj[1]
    if "feat" in obj.named_steps:
        return obj.named_steps["feat"], obj.named_steps["clf"]
    return obj.named_steps["features"], obj.named_steps["clf"]


def _col_names_from_tx(tx) -> list[str]:
    if isinstance(tx, Pipeline):
        return get_feature_names_from_pipeline(tx)
    names = []
    for name, trans, cols in tx.transformers_:
        if name == "remainder":
            continue
        if hasattr(trans, "get_feature_names_out"):
            try:
                out = list(trans.get_feature_names_out(cols if isinstance(cols, list) else None))
            except TypeError:
                out = list(trans.get_feature_names_out())
            names.extend([f"{name}__{x}" if name in {"word_tfidf", "char_tfidf"} else str(x) for x in out])
        elif isinstance(cols, list):
            names.extend(cols)
        else:
            names.append(str(cols))
    return names


def run_error_analysis_and_explainability(
    selected_pipe,
    lr_pipe,
    xgb_pipe,
    df_train_ext: pd.DataFrame,
    df_test: pd.DataFrame,
    df_test_ext: pd.DataFrame,
    threshold: float,
    reports_dir: Path,
):
    """
    Phase 10: Detailed FP/FN error analysis on the selected model, LR coefficient interpretation,
    XGBoost feature importance, SHAP explanations, and sample prediction explanations.
    """
    y_test = df_test["fraudulent"].astype(int).to_numpy()
    probs = selected_pipe.predict_proba(df_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    # Error analysis records (all FP and FN)
    err_rows = []
    for i, (_, row) in enumerate(df_test.iterrows()):
        yt = int(y_test[i])
        yp = int(preds[i])
        if yt != yp:
            err_type = "False Positive" if (yt == 0 and yp == 1) else "False Negative"
            err_rows.append({
                "job_id": row.get("job_id", i),
                "error_type": err_type,
                "true_label": yt,
                "predicted_label": yp,
                "fraud_probability": round(float(probs[i]), 4),
                "title": str(row.get("title", ""))[:120],
                "company_profile_missing": int(pd.isna(row.get("company_profile")) or not str(row.get("company_profile")).strip()),
                "salary_range_missing": int(pd.isna(row.get("salary_range")) or not str(row.get("salary_range")).strip()),
                "benefits_missing": int(pd.isna(row.get("benefits")) or not str(row.get("benefits")).strip()),
                "has_company_logo": int(row.get("has_company_logo", 0)),
                "telecommuting": int(row.get("telecommuting", 0)),
                "desc_char_len": len("" if pd.isna(row.get("description")) else str(row.get("description"))),
                "employment_type": str(row.get("employment_type", "Unspecified")),
                "description_snippet": ("" if pd.isna(row.get("description")) else str(row.get("description")))[:220].replace("\n", " "),
            })

    df_err = pd.DataFrame(err_rows)
    df_err.to_csv(reports_dir / "error_analysis.csv", index=False)

    # Explainability: LR coefficients + XGBoost feature importances
    lr_tx, lr_clf = _unpack_feature_model(lr_pipe)
    feat_names = np.array(_col_names_from_tx(lr_tx))
    coefs = lr_clf.coef_[0]

    top_fraud_idx = np.argsort(coefs)[-20:][::-1]
    top_legit_idx = np.argsort(coefs)[:20]

    imp_rows = []
    for rank, idx in enumerate(top_fraud_idx, 1):
        imp_rows.append({"source": "LR_top_fraud", "rank": rank, "feature": feat_names[idx], "weight": round(float(coefs[idx]), 4)})
    for rank, idx in enumerate(top_legit_idx, 1):
        imp_rows.append({"source": "LR_top_legitimate", "rank": rank, "feature": feat_names[idx], "weight": round(float(coefs[idx]), 4)})

    if xgb_pipe is not None:
        xgb_tx, xgb_clf = _unpack_feature_model(xgb_pipe)
        xgb_names = np.array(_col_names_from_tx(xgb_tx))
        xgb_imp = xgb_clf.feature_importances_
        top_xgb = np.argsort(xgb_imp)[-20:][::-1]
        for rank, idx in enumerate(top_xgb, 1):
            imp_rows.append({"source": "XGBoost_gain_top20", "rank": rank, "feature": xgb_names[idx], "weight": round(float(xgb_imp[idx]), 4)})

    # SHAP LinearExplainer on LR transformed features (sample of 200 train background, 200 test)
    X_bg = lr_tx.transform(df_train_ext.iloc[:200])
    X_te_sub = lr_tx.transform(df_test_ext.iloc[:200])
    explainer = shap.LinearExplainer(lr_clf, X_bg)
    shap_vals = explainer.shap_values(X_te_sub)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top_shap = np.argsort(mean_abs_shap)[-20:][::-1]
    for rank, idx in enumerate(top_shap, 1):
        imp_rows.append({"source": "SHAP_mean_abs_LR", "rank": rank, "feature": feat_names[idx], "weight": round(float(mean_abs_shap[idx]), 4)})

    df_imp = pd.DataFrame(imp_rows)
    df_imp.to_csv(reports_dir / "feature_importance.csv", index=False)

    # Plot Top 15 fraud + Top 15 genuine LR coefficients
    top_idx = np.concatenate([top_fraud_idx[:15], top_legit_idx[:15]])
    plot_df = pd.DataFrame({"feature": feat_names[top_idx], "coef": coefs[top_idx]}).sort_values("coef")
    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    colors = ["#C44E52" if c > 0 else "#4C72B0" for c in plot_df["coef"]]
    ax.barh(plot_df["feature"], plot_df["coef"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top Fraud vs. Legitimate Features (Logistic Regression Coefficients)", fontweight="bold")
    ax.set_xlabel("Coefficient (+ pushes toward Fraudulent, - pushes toward Legitimate)")
    plt.tight_layout()
    fig.savefig(reports_dir / "feature_importance_chart.png", dpi=180)
    plt.close(fig)

    # Example prediction explanations (1 TP, 1 TN, 1 FP if any, 1 FN if any)
    examples = []
    for label_name, mask in [
        ("True Positive (Correct Fraud)", (y_test == 1) & (preds == 1)),
        ("True Negative (Correct Legit)", (y_test == 0) & (preds == 0)),
        ("False Positive (Legit Flagged)", (y_test == 0) & (preds == 1)),
        ("False Negative (Fraud Missed)", (y_test == 1) & (preds == 0)),
    ]:
        idxs = np.where(mask)[0]
        if len(idxs) > 0:
            i = int(idxs[0])
            row_df = df_test.iloc[[i]]
            row_ext = df_test_ext.iloc[[i]]
            x_vec = lr_tx.transform(row_ext).toarray()[0]
            contrib = x_vec * coefs
            top_pos = np.argsort(contrib)[-5:][::-1]
            top_neg = np.argsort(contrib)[:5]
            examples.append({
                "case": label_name,
                "job_id": int(row_df.iloc[0].get("job_id", i)),
                "title": str(row_df.iloc[0].get("title", "")),
                "fraud_probability": round(float(probs[i]), 4),
                "top_fraud_drivers": [{"feature": str(feat_names[j]), "contribution": round(float(contrib[j]), 4)} for j in top_pos if contrib[j] > 0],
                "top_legit_drivers": [{"feature": str(feat_names[j]), "contribution": round(float(contrib[j]), 4)} for j in top_neg if contrib[j] < 0],
            })

    (reports_dir / "example_explanations.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")
    return df_err, df_imp, examples


def run_robustness_tests(
    model_builder,
    fitted_pipe,
    df_full: pd.DataFrame,
    df_test: pd.DataFrame,
    threshold: float,
    reports_dir: Path,
) -> pd.DataFrame:
    """
    Phase 11: Perturbation robustness, missing fields, extreme lengths, OOV text,
    varying class priors, noise, near-duplicates, and group-deduplicated split.
    """
    y_test = df_test["fraudulent"].astype(int).to_numpy()
    rows = []

    def _eval_df(scenario_name: str, df_mod: pd.DataFrame, y_true: np.ndarray, split_note: str):
        scores = fitted_pipe.predict_proba(df_mod)[:, 1]
        preds = (scores >= threshold).astype(int)
        m = compute_all_metrics(y_true, preds, scores, model_name=scenario_name)
        rows.append({
            "scenario": scenario_name,
            "evaluation_type": split_note,
            "n_samples": len(y_true),
            "fraud_rate_pct": round(float(np.mean(y_true) * 100), 2),
            "fraud_precision": m["fraud_precision"],
            "fraud_recall": m["fraud_recall"],
            "fraud_f1": m["fraud_f1"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
        })

    # Baseline untouched test
    _eval_df("0. Standard Held-Out Test (Baseline)", df_test, y_test, "Standard held-out test")

    # 1. Missing text fields (blank company_profile, requirements, benefits)
    df_miss = df_test.copy()
    for c in ["company_profile", "requirements", "benefits"]:
        df_miss[c] = ""
    _eval_df("1. Missing Metadata Text (profile/req/benefits blank)", df_miss, y_test, "Perturbed test")

    # 2. Slight description modifications + noisy HTML/casing
    df_noisy = df_test.copy()
    df_noisy["description"] = df_noisy["description"].fillna("").apply(
        lambda s: f"<p>URGENT NOTICE:</p> {s.upper()} !!! Check http://example.com"
    )
    _eval_df("2. Noisy Text (HTML + CAPS + URL injection)", df_noisy, y_test, "Perturbed test")

    # 3. Unusually short descriptions (first 4 words only)
    df_short = df_test.copy()
    df_short["description"] = df_short["description"].fillna("").apply(lambda s: " ".join(s.split()[:4]))
    _eval_df("3. Unusually Short Descriptions (<=4 words)", df_short, y_test, "Perturbed test")

    # 4. Unusually long descriptions (repeated 5x)
    df_long = df_test.copy()
    df_long["description"] = df_long["description"].fillna("").apply(lambda s: " ".join([s] * 5))
    _eval_df("4. Unusually Long Descriptions (5x repeated)", df_long, y_test, "Perturbed test")

    # 5. Unseen OOV vocabulary appended
    df_oov = df_test.copy()
    df_oov["description"] = df_oov["description"].fillna("") + " xzqvortex blimflark quantumflux99"
    _eval_df("5. Unseen OOV Vocabulary Injected", df_oov, y_test, "Perturbed test")

    # 6. Different fraud-to-genuine ratios on test set (1%, 5%, 10%, 20%)
    rng = np.random.default_rng(RANDOM_STATE)
    fraud_idx = np.where(y_test == 1)[0]
    legit_idx = np.where(y_test == 0)[0]
    for target_rate in [0.01, 0.10, 0.20]:
        # sample fraud or legit to achieve desired rate
        n_fraud = len(fraud_idx)
        desired_legit = int(n_fraud * (1.0 - target_rate) / target_rate)
        if desired_legit <= len(legit_idx):
            chosen_legit = rng.choice(legit_idx, size=desired_legit, replace=False)
            chosen_fraud = fraud_idx
        else:
            chosen_legit = legit_idx
            desired_fraud = max(1, int(len(legit_idx) * target_rate / (1.0 - target_rate)))
            chosen_fraud = rng.choice(fraud_idx, size=desired_fraud, replace=False)
        sub_idx = np.concatenate([chosen_legit, chosen_fraud])
        _eval_df(f"6. Resampled Test Ratio ({int(target_rate*100)}% fraud)", df_test.iloc[sub_idx], y_test[sub_idx], "Ratio-adjusted test")

    # 7. Group-deduplicated split (StratifiedGroupKFold by text hash -> zero duplicate leakage)
    tr_grp, te_grp = get_group_deduplicated_splits(df_full, random_state=RANDOM_STATE)
    df_tr_g = df_full.loc[tr_grp]
    df_te_g = df_full.loc[te_grp]
    y_tr_g = df_tr_g["fraudulent"].astype(int).to_numpy()
    y_te_g = df_te_g["fraudulent"].astype(int).to_numpy()

    grp_pipe = model_builder()
    grp_pipe.fit(df_tr_g, y_tr_g)
    grp_scores = grp_pipe.predict_proba(df_te_g)[:, 1]
    grp_preds = (grp_scores >= threshold).astype(int)
    m_grp = compute_all_metrics(y_te_g, grp_preds, grp_scores, model_name="Group-Deduplicated Split")
    rows.append({
        "scenario": "7. Group-Deduplicated Split (Zero Text-Duplicate Leakage)",
        "evaluation_type": "Deduplicated group holdout",
        "n_samples": len(y_te_g),
        "fraud_rate_pct": round(float(np.mean(y_te_g) * 100), 2),
        "fraud_precision": m_grp["fraud_precision"],
        "fraud_recall": m_grp["fraud_recall"],
        "fraud_f1": m_grp["fraud_f1"],
        "roc_auc": m_grp["roc_auc"],
        "pr_auc": m_grp["pr_auc"],
    })

    df_rob = pd.DataFrame(rows)
    df_rob.to_csv(reports_dir / "robustness_results.csv", index=False)
    return df_rob


def run_inference_benchmark(
    model_path: Path,
    df_test: pd.DataFrame,
    reports_dir: Path,
    n_single: int = 300,
) -> pd.DataFrame:
    """Phase 12: Measure latency (mean, median, P95), throughput, model size, and memory usage."""
    tracemalloc.start()
    pipe = joblib.load(model_path)
    _, peak_load_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    samples = df_test.iloc[:n_single].to_dict(orient="records")

    # Warm-up
    for s in samples[:20]:
        _ = pipe.predict_proba([s])[:, 1]

    # Single-sample latency (measured without tracemalloc overhead)
    latencies_ms = []
    for s in samples:
        t0 = time.perf_counter()
        _ = pipe.predict_proba([s])[:, 1]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Separate memory pass
    tracemalloc.start()
    for s in samples[:20]:
        _ = pipe.predict_proba([s])[:, 1]
    _, peak_inf_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    lat_arr = np.array(latencies_ms)
    rows = [{
        "mode": "Single-record (n=300)",
        "batch_size": 1,
        "mean_latency_ms": round(float(np.mean(lat_arr)), 3),
        "median_latency_ms": round(float(np.median(lat_arr)), 3),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "throughput_preds_per_sec": round(1000.0 / float(np.mean(lat_arr)), 1),
        "model_file_size_mb": round(file_size_mb, 3),
        "peak_traced_mem_mb": round(max(peak_load_bytes, peak_inf_bytes) / (1024 * 1024), 3),
    }]

    # Batch predictions
    for bs in [32, 128, 512]:
        batch_df = df_test.iloc[:bs]
        _ = pipe.predict_proba(batch_df)[:, 1]  # warm-up
        b_lats = []
        for _ in range(10):
            t0 = time.perf_counter()
            _ = pipe.predict_proba(batch_df)[:, 1]
            b_lats.append((time.perf_counter() - t0) * 1000.0)
        b_arr = np.array(b_lats)
        mean_b_ms = float(np.mean(b_arr))
        rows.append({
            "mode": f"Batch (size={bs}, 10 runs)",
            "batch_size": bs,
            "mean_latency_ms": round(mean_b_ms, 3),
            "median_latency_ms": round(float(np.median(b_arr)), 3),
            "p95_latency_ms": round(float(np.percentile(b_arr, 95)), 3),
            "throughput_preds_per_sec": round((bs * 1000.0) / mean_b_ms, 1),
            "model_file_size_mb": round(file_size_mb, 3),
            "peak_traced_mem_mb": round(peak_inf_bytes / (1024 * 1024), 3),
        })

    df_bench = pd.DataFrame(rows)
    df_bench.to_csv(reports_dir / "inference_benchmark.csv", index=False)
    return df_bench
