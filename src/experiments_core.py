"""Core ML experiments: Phases 1-6 (Baseline, 7-Model Benchmark, 5-Fold CV, Threshold Tuning)."""

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data_validation import RANDOM_STATE, TEXT_FIELDS, CAT_COLS
from src.preprocessing import build_column_transformer, build_feature_transformer, clean_text
from src.metrics import (
    compute_all_metrics,
    save_classification_report_txt,
    plot_confusion_matrix_heatmap,
    plot_roc_curves,
    plot_pr_curves,
    plot_model_comparison_bar,
)


def _get_scores(estimator, X):
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return estimator.predict(X)


def evaluate_existing_baseline(df_test: pd.DataFrame, reports_dir: Path) -> pd.DataFrame:
    """Phase 1: Evaluate the existing serialized baseline model artifacts on the untouched 20% test set."""
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    scaler = joblib.load("minmax_scaler.pkl")
    model = joblib.load("best_logistic_regression_model.pkl")

    struct_cols = list(scaler.feature_names_in_)
    from scipy.sparse import hstack, csr_matrix

    combined_texts = []
    rows = []
    for _, r in df_test.iterrows():
        raw = " ".join("" if pd.isna(r[f]) else str(r[f]) for f in TEXT_FIELDS)
        cleaned = clean_text(raw)
        combined_texts.append(cleaned)
        row = {
            "telecommuting": int(r["telecommuting"]),
            "has_company_logo": int(r["has_company_logo"]),
            "has_questions": int(r["has_questions"]),
            "company_profile_missing": int(pd.isna(r["company_profile"]) or len(str(r["company_profile"]).strip()) == 0),
            "requirements_missing": int(pd.isna(r["requirements"]) or len(str(r["requirements"]).strip()) == 0),
            "benefits_missing": int(pd.isna(r["benefits"]) or len(str(r["benefits"]).strip()) == 0),
            "salary_range_missing": int(pd.isna(r["salary_range"]) or len(str(r["salary_range"]).strip()) == 0),
            "text_len": len(cleaned),
            "word_count": len(cleaned.split()),
        }
        for c in CAT_COLS:
            val = r[c]
            row[c] = "Unspecified" if pd.isna(val) or not str(val).strip() else str(val)
        rows.append(row)

    text_vec = tfidf.transform(combined_texts)
    row_df = pd.get_dummies(pd.DataFrame(rows), columns=CAT_COLS).reindex(columns=struct_cols, fill_value=0)
    struct_scaled = scaler.transform(row_df)
    X_test_base = hstack([text_vec, csr_matrix(struct_scaled)]).tocsr()

    y_test = df_test["fraudulent"].astype(int).to_numpy()
    y_score = model.predict_proba(X_test_base)[:, 1]
    y_pred = (y_score >= 0.5).astype(int)

    metrics = compute_all_metrics(y_test, y_pred, y_score, model_name="Baseline Saved LR (C=10, thresh=0.5)")
    df_out = pd.DataFrame([metrics])
    df_out.to_csv(reports_dir / "baseline_metrics.csv", index=False)
    save_classification_report_txt(
        y_test, y_pred, reports_dir / "classification_reports" / "baseline_saved_lr.txt", "Baseline Saved LR (C=10)"
    )
    plot_confusion_matrix_heatmap(
        confusion_matrix(y_test, y_pred, labels=[0, 1]),
        reports_dir / "confusion_matrices" / "baseline_saved_lr.png",
        "Confusion Matrix — Baseline Saved LR",
    )
    return df_out


def build_candidate_classifiers(scale_pos_weight: float):
    """Return dictionary of Phase 3 classifiers (fitted on shared train-only ColumnTransformer matrix)."""
    return {
        "Dummy Classifier (Majority)": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression (Balanced)": LogisticRegression(
            C=5.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE
        ),
        "Linear SVM (Balanced, Calibrated)": CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE),
            cv=3,
            method="sigmoid",
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=250, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting (SVD+Struct)": Pipeline([
            ("svd", TruncatedSVD(n_components=80, random_state=RANDOM_STATE)),
            ("clf", GradientBoostingClassifier(
                n_estimators=120, learning_rate=0.1, max_depth=3, subsample=0.8, random_state=RANDOM_STATE
            )),
        ]),
        "XGBoost (Weighted)": XGBClassifier(
            n_estimators=220, max_depth=5, learning_rate=0.1,
            subsample=0.85, colsample_bytree=0.3,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist",
        ),
        "LightGBM (Balanced)": LGBMClassifier(
            n_estimators=220, learning_rate=0.08, num_leaves=31,
            subsample=0.85, colsample_bytree=0.3,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
    }


def run_model_comparison(df_train_ext: pd.DataFrame, df_val_ext: pd.DataFrame, df_test_ext: pd.DataFrame, y_train, y_val, y_test, reports_dir: Path):
    """Phases 3 & 4: Fit feature transformer strictly on Train, train all 8 models on Train, record Val & Test metrics."""
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    col_tx = build_column_transformer("full_combined", max_features=8000, scaler_type="minmax")
    X_tr = col_tx.fit_transform(df_train_ext)
    X_va = col_tx.transform(df_val_ext)
    X_te = col_tx.transform(df_test_ext)

    models = build_candidate_classifiers(scale_pos_weight)
    test_rows = []
    val_rows = []
    test_scores = {}
    fitted_pipes = {}

    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_tr, y_train)
        fit_time = time.perf_counter() - t0

        val_score = _get_scores(clf, X_va)
        val_pred = clf.predict(X_va)
        val_m = compute_all_metrics(y_val, val_pred, val_score, model_name=name)
        val_m["train_time_sec"] = round(fit_time, 2)
        val_rows.append(val_m)

        test_score = _get_scores(clf, X_te)
        test_pred = clf.predict(X_te)
        test_m = compute_all_metrics(y_test, test_pred, test_score, model_name=name)
        test_m["train_time_sec"] = round(fit_time, 2)
        test_rows.append(test_m)

        test_scores[name] = None if "Dummy" in name else test_score
        fitted_pipes[name] = (col_tx, clf)

        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_").replace(",", "")
        save_classification_report_txt(
            y_test, test_pred, reports_dir / "classification_reports" / f"{slug}.txt", name
        )
        plot_confusion_matrix_heatmap(
            confusion_matrix(y_test, test_pred, labels=[0, 1]),
            reports_dir / "confusion_matrices" / f"{slug}.png",
            f"Confusion Matrix — {name}",
        )
        print(f"  [Model Benchmark] {name}: Test F1={test_m['fraud_f1']:.4f}, Recall={test_m['fraud_recall']:.4f}, PR-AUC={test_m['pr_auc']} ({fit_time:.1f}s)")

    df_test_res = pd.DataFrame(test_rows).sort_values("fraud_f1", ascending=False)
    df_val_res = pd.DataFrame(val_rows).sort_values("fraud_f1", ascending=False)
    df_test_res.to_csv(reports_dir / "model_comparison.csv", index=False)
    df_val_res.to_csv(reports_dir / "model_comparison_validation.csv", index=False)

    plot_roc_curves(y_test, test_scores, reports_dir / "roc_curves" / "roc_comparison.png")
    plot_pr_curves(y_test, test_scores, reports_dir / "precision_recall_curves" / "pr_comparison.png")
    plot_model_comparison_bar(
        df_test_res[df_test_res["model"] != "Dummy Classifier (Majority)"],
        reports_dir / "model_comparison_chart.png",
    )

    return df_test_res, df_val_res, fitted_pipes


def run_cross_validation(df_train_val_ext: pd.DataFrame, y_tv: np.ndarray, reports_dir: Path) -> pd.DataFrame:
    """Phase 5: 5-fold Stratified Cross-Validation on candidate models inside train_val (fit strictly per fold)."""
    neg_count = int((y_tv == 0).sum())
    pos_count = int((y_tv == 1).sum())
    spw = neg_count / max(pos_count, 1)

    candidates = {
        "Logistic Regression (Balanced)": lambda: Pipeline([
            ("features", build_column_transformer("full_combined", max_features=8000, scaler_type="minmax")),
            ("clf", LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE)),
        ]),
        "Linear SVM (Balanced, Calibrated)": lambda: Pipeline([
            ("features", build_column_transformer("full_combined", max_features=8000, scaler_type="minmax")),
            ("clf", CalibratedClassifierCV(
                LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE),
                cv=3,
                method="sigmoid",
            )),
        ]),
        "Random Forest (Balanced)": lambda: Pipeline([
            ("features", build_column_transformer("full_combined", max_features=8000, scaler_type="minmax")),
            ("clf", RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            )),
        ]),
        "XGBoost (Weighted)": lambda: Pipeline([
            ("features", build_column_transformer("full_combined", max_features=8000, scaler_type="minmax")),
            ("clf", XGBClassifier(
                n_estimators=180, max_depth=5, learning_rate=0.1,
                subsample=0.85, colsample_bytree=0.3, scale_pos_weight=spw,
                eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist",
            )),
        ]),
        "LightGBM (Balanced)": lambda: Pipeline([
            ("features", build_column_transformer("full_combined", max_features=8000, scaler_type="minmax")),
            ("clf", LGBMClassifier(
                n_estimators=200, learning_rate=0.08, num_leaves=31,
                subsample=0.85, colsample_bytree=0.3, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
            )),
        ]),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, builder in candidates.items():
        t_cv = time.perf_counter()
        fold_metrics = {"accuracy": [], "precision": [], "recall": [], "f1": [], "roc_auc": [], "pr_auc": []}
        for fold_idx, (tr_i, va_i) in enumerate(skf.split(df_train_val_ext, y_tv), start=1):
            df_tr = df_train_val_ext.iloc[tr_i]
            df_va = df_train_val_ext.iloc[va_i]
            y_tr, y_va = y_tv[tr_i], y_tv[va_i]

            pipe = builder()
            pipe.fit(df_tr, y_tr)
            y_pred = pipe.predict(df_va)
            y_score = _get_scores(pipe, df_va)

            fold_metrics["accuracy"].append(accuracy_score(y_va, y_pred))
            fold_metrics["precision"].append(precision_score(y_va, y_pred, zero_division=0))
            fold_metrics["recall"].append(recall_score(y_va, y_pred, zero_division=0))
            fold_metrics["f1"].append(f1_score(y_va, y_pred, zero_division=0))
            fold_metrics["roc_auc"].append(roc_auc_score(y_va, y_score))
            fold_metrics["pr_auc"].append(average_precision_score(y_va, y_score))

        row = {"model": name}
        for m_name, vals in fold_metrics.items():
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1))
            row[f"{m_name}_mean"] = round(mean_v, 4)
            row[f"{m_name}_std"] = round(std_v, 4)
            row[f"{m_name}_summary"] = f"{mean_v:.4f} ± {std_v:.4f}"
        rows.append(row)
        print(f"  [5-Fold CV] {name}: F1={row['f1_summary']}, PR-AUC={row['pr_auc_summary']} ({time.perf_counter()-t_cv:.1f}s)")

    df_cv = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    df_cv.to_csv(reports_dir / "cross_validation_results.csv", index=False)
    return df_cv


def run_threshold_optimization(
    fitted_pipe,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    reports_dir: Path,
    model_label: str = "Selected Model",
):
    """
    Phase 6: Optimize threshold strictly on Validation set (0.10..0.90).
    Identify max-F1, high-recall (>=0.90), and balanced operating points.
    Evaluate selected threshold ONCE on untouched Test set.
    """
    y_val = df_val["fraudulent"].astype(int).to_numpy()
    val_scores = _get_scores(fitted_pipe, df_val)
    val_pr_auc = float(average_precision_score(y_val, val_scores))

    thresholds = np.round(np.arange(0.10, 0.91, 0.05), 2)
    rows = []
    for t in thresholds:
        preds = (val_scores >= t).astype(int)
        m = compute_all_metrics(y_val, preds, val_scores, model_name=model_label)
        rows.append({
            "split": "validation",
            "threshold": float(t),
            "precision": m["fraud_precision"],
            "recall": m["fraud_recall"],
            "f1": m["fraud_f1"],
            "fpr": m["fpr"],
            "fnr": m["fnr"],
            "tn": m["tn"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tp": m["tp"],
            "pr_auc": round(val_pr_auc, 4),
        })

    df_thresh = pd.DataFrame(rows)

    # 1. Max F1 threshold on validation
    best_f1_row = df_thresh.loc[df_thresh["f1"].idxmax()]
    # 2. High recall threshold (recall >= 0.90 with highest precision, fallback max recall)
    high_rec_candidates = df_thresh[df_thresh["recall"] >= 0.90]
    if len(high_rec_candidates) > 0:
        best_recall_row = high_rec_candidates.sort_values(["precision", "recall"], ascending=[False, False]).iloc[0]
    else:
        best_recall_row = df_thresh.loc[df_thresh["recall"].idxmax()]
    # 3. Balanced trade-off (smallest |precision - recall| among thresholds with f1 >= 0.80 * max_f1)
    viable = df_thresh[df_thresh["f1"] >= 0.85 * best_f1_row["f1"]].copy()
    viable["pr_gap"] = (viable["precision"] - viable["recall"]).abs()
    best_balanced_row = viable.sort_values(["pr_gap", "f1"], ascending=[True, False]).iloc[0]

    # Plot validation threshold curves
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df_thresh["threshold"], df_thresh["precision"], marker="o", label="Precision (Fraud)")
    ax.plot(df_thresh["threshold"], df_thresh["recall"], marker="s", label="Recall (Fraud)")
    ax.plot(df_thresh["threshold"], df_thresh["f1"], marker="^", lw=2.2, label="F1-score (Fraud)")
    ax.axvline(best_f1_row["threshold"], color="crimson", linestyle="--", label=f"Best Max-F1 ({best_f1_row['threshold']:.2f})")
    ax.axvline(best_recall_row["threshold"], color="darkorange", linestyle=":", label=f"High-Recall ({best_recall_row['threshold']:.2f})")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Validation Threshold Optimization — {model_label}", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(reports_dir / "threshold_performance.png", dpi=180)
    plt.close(fig)

    # Evaluate the selected max-F1 threshold ONCE on untouched test set
    selected_t = float(best_f1_row["threshold"])
    y_test = df_test["fraudulent"].astype(int).to_numpy()
    test_scores = _get_scores(fitted_pipe, df_test)
    test_preds = (test_scores >= selected_t).astype(int)
    test_m = compute_all_metrics(y_test, test_preds, test_scores, model_name=f"{model_label} (thresh={selected_t:.2f})")

    # Append final untouched test row to threshold CSV for full audit trail
    test_row = {
        "split": "test_untouched_selected",
        "threshold": selected_t,
        "precision": test_m["fraud_precision"],
        "recall": test_m["fraud_recall"],
        "f1": test_m["fraud_f1"],
        "fpr": test_m["fpr"],
        "fnr": test_m["fnr"],
        "tn": test_m["tn"],
        "fp": test_m["fp"],
        "fn": test_m["fn"],
        "tp": test_m["tp"],
        "pr_auc": test_m["pr_auc"],
    }
    df_out = pd.concat([df_thresh, pd.DataFrame([test_row])], ignore_index=True)
    df_out.to_csv(reports_dir / "threshold_analysis.csv", index=False)

    return {
        "table": df_out,
        "best_f1_val": best_f1_row.to_dict(),
        "best_high_recall_val": best_recall_row.to_dict(),
        "best_balanced_val": best_balanced_row.to_dict(),
        "selected_threshold": selected_t,
        "test_at_selected": test_m,
    }
