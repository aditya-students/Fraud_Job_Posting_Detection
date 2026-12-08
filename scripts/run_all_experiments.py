"""End-to-end reproducible ML experimentation runner (Phases 1-13)."""

from pathlib import Path
import json
import platform
import sys
import time
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix

from src.data_validation import (
    RANDOM_STATE,
    load_dataset,
    validate_dataset,
    get_standard_splits,
)
from src.preprocessing import (
    JobPostingFeatureFrameBuilder,
    build_column_transformer,
    build_feature_transformer,
)
from src.metrics import compute_all_metrics, save_classification_report_txt, plot_confusion_matrix_heatmap
from src.experiments_core import (
    evaluate_existing_baseline,
    run_model_comparison,
    run_cross_validation,
    run_threshold_optimization,
)
from src.experiments_advanced import (
    run_feature_ablation,
    run_class_imbalance_experiments,
    run_nlp_comparison,
    run_error_analysis_and_explainability,
    run_robustness_tests,
    run_inference_benchmark,
)


def select_and_tune_final_model(
    df_train_ext: pd.DataFrame,
    df_val_ext: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    use_char_ngrams: bool,
):
    """
    Phase 13 candidate tuning strictly on Validation split (zero test-set peeking).
    Compares tuned LogisticRegression, Calibrated LinearSVC, XGBoost, and LightGBM.
    Returns best_name, fitted full raw-input Pipeline, and raw-input builder callable.
    """
    spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    max_f = 10000

    # Fit shared ColumnTransformer once on df_train_ext for fast val tuning
    col_tx = build_column_transformer("full_combined", max_features=max_f, use_char_ngrams=use_char_ngrams)
    X_tr = col_tx.fit_transform(df_train_ext)
    X_va = col_tx.transform(df_val_ext)

    def _make_raw_builder(clf_factory):
        def _build():
            return Pipeline([
                ("feat", build_feature_transformer("full_combined", max_features=max_f, use_char_ngrams=use_char_ngrams)),
                ("clf", clf_factory()),
            ])
        return _build

    candidates = {
        "LR_C1": lambda: LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE),
        "LR_C5": lambda: LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE),
        "LR_C10": lambda: LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE),
        "LinearSVC_C0.5_Cal": lambda: CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), cv=3, method="sigmoid"
        ),
        "LinearSVC_C1.0_Cal": lambda: CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE), cv=3, method="sigmoid"
        ),
        "XGBoost_Tuned": lambda: XGBClassifier(
            n_estimators=220, max_depth=5, learning_rate=0.1,
            subsample=0.85, colsample_bytree=0.3, scale_pos_weight=spw,
            eval_metric="aucpr", random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist",
        ),
        "LightGBM_Tuned": lambda: LGBMClassifier(
            n_estimators=220, learning_rate=0.08, num_leaves=31,
            subsample=0.85, colsample_bytree=0.3, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        ),
    }

    val_rows = []
    fitted_clfs = {}
    for name, clf_factory in candidates.items():
        clf = clf_factory()
        t0 = time.perf_counter()
        clf.fit(X_tr, y_train)
        fit_t = time.perf_counter() - t0
        scores = clf.predict_proba(X_va)[:, 1]
        preds = (scores >= 0.5).astype(int)
        m = compute_all_metrics(y_val, preds, scores, model_name=name)
        m["train_time_sec"] = round(fit_t, 2)
        val_rows.append(m)
        fitted_clfs[name] = (clf, clf_factory)
        print(f"  [Val Tuning] {name}: Val F1={m['fraud_f1']:.4f}, Recall={m['fraud_recall']:.4f}, PR-AUC={m['pr_auc']:.4f} ({fit_t:.1f}s)")

    df_tune = pd.DataFrame(val_rows).sort_values(["pr_auc", "fraud_f1"], ascending=[False, False])
    best_name = df_tune.iloc[0]["model"]
    best_clf, best_factory = fitted_clfs[best_name]

    # Wrap into an end-to-end raw-DataFrame Pipeline (already fitted on train!)
    best_pipe = Pipeline([
        ("feat", Pipeline([
            ("extract", JobPostingFeatureFrameBuilder(include_engineered=True)),
            ("features", col_tx),
        ])),
        ("clf", best_clf),
    ])
    return best_name, best_pipe, _make_raw_builder(best_factory), df_tune


def main():
    t_start = time.perf_counter()
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["classification_reports", "confusion_matrices", "roc_curves", "precision_recall_curves"]:
        (reports_dir / sub).mkdir(parents=True, exist_ok=True)

    print("=== PHASE 2: Dataset Loading & Validation ===")
    df = load_dataset(ROOT / "data" / "fake_job_postings.csv")
    val_summary = validate_dataset(df, out_json=reports_dir / "data_validation_summary.json")
    print(f"Loaded {val_summary['n_rows']} rows ({val_summary['fraud_rate_pct']}% fraud). "
          f"Exact text dupes: {val_summary['exact_text_dupes']}, Conflicting labels: {val_summary['inconsistent_labels_on_duplicate_text']}")

    splits = get_standard_splits(df, random_state=RANDOM_STATE)
    df_train = df.loc[splits["train_idx"]].copy()
    df_val = df.loc[splits["val_idx"]].copy()
    df_train_val = df.loc[splits["train_val_idx"]].copy()
    df_test = df.loc[splits["test_idx"]].copy()

    y_train = df_train["fraudulent"].astype(int).to_numpy()
    y_val = df_val["fraudulent"].astype(int).to_numpy()
    y_tv = df_train_val["fraudulent"].astype(int).to_numpy()
    y_test = df_test["fraudulent"].astype(int).to_numpy()
    print(f"Splits -> Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

    print("\n=== Pre-extracting stateless row-pure text/engineered frames ===")
    t_ext = time.perf_counter()
    ext_builder = JobPostingFeatureFrameBuilder(include_engineered=True)
    df_ext_all = ext_builder.transform(df)
    df_ext_all.index = df.index
    df_train_ext = df_ext_all.loc[splits["train_idx"]]
    df_val_ext = df_ext_all.loc[splits["val_idx"]]
    df_train_val_ext = df_ext_all.loc[splits["train_val_idx"]]
    df_test_ext = df_ext_all.loc[splits["test_idx"]]
    print(f"Extracted {len(df_ext_all)} row-pure feature frames in {time.perf_counter() - t_ext:.1f}s")

    print("\n=== PHASE 1: Baseline Saved Model Evaluation ===")
    df_base = evaluate_existing_baseline(df_test, reports_dir)
    print(df_base[["model", "accuracy", "fraud_precision", "fraud_recall", "fraud_f1", "roc_auc", "pr_auc"]].to_string(index=False))

    print("\n=== PHASES 3 & 4: 8-Model Benchmark (Train -> Test) ===")
    df_models, df_models_val, fitted_pipes = run_model_comparison(
        df_train_ext, df_val_ext, df_test_ext, y_train, y_val, y_test, reports_dir
    )

    print("\n=== PHASE 5: 5-Fold Stratified Cross-Validation (on Train+Val) ===")
    df_cv = run_cross_validation(df_train_val_ext, y_tv, reports_dir)

    print("\n=== PHASE 7: Feature Engineering & Ablation Experiments ===")
    df_abl = run_feature_ablation(df_train_ext, df_val_ext, df_test_ext, y_train, y_val, y_test, reports_dir)
    e1_val = df_abl.loc[df_abl["config"] == "E1: Full Combined (Word TF-IDF+Eng+OHE)", "val_pr_auc"].values[0]
    e2_val = df_abl.loc[df_abl["config"] == "E2: Full Combined + Char N-grams", "val_pr_auc"].values[0]
    use_char = bool(e2_val > e1_val)
    print(f"  -> Char n-grams check on Val PR-AUC: E1={e1_val:.4f}, E2={e2_val:.4f} => use_char_ngrams={use_char}")

    print("\n=== PHASE 8: Class Imbalance Experiments ===")
    df_imb = run_class_imbalance_experiments(df_train_ext, df_val_ext, df_test_ext, y_train, y_val, y_test, reports_dir)

    print("\n=== PHASE 9: Advanced NLP Comparison (TF-IDF vs SentenceTransformer) ===")
    df_nlp = run_nlp_comparison(df_train, df_train_ext, df_test, df_test_ext, y_train, y_test, reports_dir)

    print("\n=== PHASE 13 (Part 1): Validation-Only Model Selection ===")
    best_name, best_val_pipe, best_builder, df_tune = select_and_tune_final_model(
        df_train_ext, df_val_ext, y_train, y_val, use_char_ngrams=use_char
    )
    df_tune.to_csv(reports_dir / "validation_tuning_results.csv", index=False)
    print(f"  -> Selected Model (by Val PR-AUC & F1): {best_name}")

    print("\n=== PHASE 6: Threshold Optimization (Validation -> Single Untouched Test Eval) ===")
    thresh_res = run_threshold_optimization(best_val_pipe, df_val, df_test, reports_dir, model_label=best_name)
    selected_threshold = thresh_res["selected_threshold"]
    print(f"  -> Val Max-F1 threshold: {selected_threshold:.2f} | Untouched Test F1={thresh_res['test_at_selected']['fraud_f1']:.4f}, "
          f"Recall={thresh_res['test_at_selected']['fraud_recall']:.4f}, Precision={thresh_res['test_at_selected']['fraud_precision']:.4f}, PR-AUC={thresh_res['test_at_selected']['pr_auc']:.4f}")

    lr_explain_pipe = fitted_pipes["Logistic Regression (Balanced)"]
    xgb_pipe = fitted_pipes["XGBoost (Weighted)"]

    print("\n=== PHASE 10: Error Analysis & Explainability ===")
    df_err, df_imp, examples = run_error_analysis_and_explainability(
        best_val_pipe, lr_explain_pipe, xgb_pipe, df_train_ext, df_test, df_test_ext, selected_threshold, reports_dir
    )
    print(f"  -> Saved {len(df_err)} error records and {len(df_imp)} feature importance rows.")

    print("\n=== PHASE 11: Robustness & Generalization Testing ===")
    df_rob = run_robustness_tests(best_builder, best_val_pipe, df, df_test, selected_threshold, reports_dir)
    print(df_rob[["scenario", "n_samples", "fraud_f1", "fraud_recall", "pr_auc"]].to_string(index=False))

    print("\n=== PHASE 13 (Part 2): Final Production Model Persistence (Refit on Train+Val) ===")
    final_prod_pipe = best_builder()
    final_prod_pipe.fit(df_train_val, y_tv)

    final_test_scores = final_prod_pipe.predict_proba(df_test)[:, 1]
    final_test_preds = (final_test_scores >= selected_threshold).astype(int)
    final_test_m = compute_all_metrics(
        y_test, final_test_preds, final_test_scores,
        model_name=f"Final {best_name} (Train+Val fit, thresh={selected_threshold:.2f})",
    )
    pd.DataFrame([final_test_m]).to_csv(reports_dir / "final_model_test_metrics.csv", index=False)
    save_classification_report_txt(
        y_test, final_test_preds, reports_dir / "classification_reports" / "final_selected_model.txt", final_test_m["model"]
    )
    plot_confusion_matrix_heatmap(
        confusion_matrix(y_test, final_test_preds, labels=[0, 1]),
        reports_dir / "confusion_matrices" / "final_selected_model.png",
        f"Confusion Matrix — Final {best_name} (t={selected_threshold:.2f})",
    )

    model_artifact_path = ROOT / "final_fraud_pipeline.joblib"
    joblib.dump(final_prod_pipe, model_artifact_path)

    metadata = {
        "selected_model_name": best_name,
        "use_char_ngrams": use_char,
        "selected_threshold": selected_threshold,
        "threshold_options": {
            "max_f1_val": thresh_res["best_f1_val"],
            "high_recall_val": thresh_res["best_high_recall_val"],
            "balanced_val": thresh_res["best_balanced_val"],
        },
        "train_fit_untouched_test_metrics": thresh_res["test_at_selected"],
        "train_val_refit_test_metrics": final_test_m,
        "environment": {
            "python": sys.version.split()[0],
            "os": platform.platform(),
            "processor": platform.processor(),
        },
    }
    (ROOT / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== PHASE 12: Inference Performance Benchmark ===")
    df_bench = run_inference_benchmark(model_artifact_path, df_test, reports_dir)
    print(df_bench.to_string(index=False))

    print(f"\nALL EXPERIMENTS COMPLETED SUCCESSFULLY in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
