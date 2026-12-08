"""Finish Phase 13 Part 2 (refit selected LightGBM_Tuned on Train+Val) and Phase 12 (Inference Benchmark)."""

from pathlib import Path
import json
import platform
import sys
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_validation import RANDOM_STATE, load_dataset, get_standard_splits
from src.preprocessing import build_feature_transformer
from src.metrics import compute_all_metrics, save_classification_report_txt, plot_confusion_matrix_heatmap
from src.experiments_advanced import run_inference_benchmark


def main():
    reports_dir = ROOT / "reports"
    df = load_dataset(ROOT / "data" / "fake_job_postings.csv")
    splits = get_standard_splits(df, random_state=RANDOM_STATE)
    df_train_val = df.loc[splits["train_val_idx"]].copy()
    df_test = df.loc[splits["test_idx"]].copy()
    y_tv = df_train_val["fraudulent"].astype(int).to_numpy()
    y_test = df_test["fraudulent"].astype(int).to_numpy()

    selected_threshold = 0.35
    best_name = "LightGBM_Tuned"

    final_prod_pipe = Pipeline([
        ("feat", build_feature_transformer("full_combined", max_features=10000, use_char_ngrams=False)),
        ("clf", LGBMClassifier(
            n_estimators=220, learning_rate=0.08, num_leaves=31,
            subsample=0.85, colsample_bytree=0.3, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )),
    ])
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

    df_thresh = pd.read_csv(reports_dir / "threshold_analysis.csv")
    df_val_t = df_thresh[df_thresh["split"] == "validation"]
    best_f1_row = df_val_t.loc[df_val_t["f1"].idxmax()].to_dict()
    high_rec_row = df_val_t.loc[df_val_t["recall"].idxmax()].to_dict()
    viable = df_val_t[df_val_t["f1"] >= 0.85 * best_f1_row["f1"]].copy()
    viable["pr_gap"] = (viable["precision"] - viable["recall"]).abs()
    balanced_row = viable.sort_values(["pr_gap", "f1"], ascending=[True, False]).iloc[0].to_dict()

    train_test_row = df_thresh[df_thresh["split"] == "test_untouched_selected"].iloc[0].to_dict()

    metadata = {
        "selected_model_name": best_name,
        "use_char_ngrams": False,
        "selected_threshold": selected_threshold,
        "threshold_options": {
            "max_f1_val": best_f1_row,
            "high_recall_val": high_rec_row,
            "balanced_val": balanced_row,
        },
        "train_fit_untouched_test_summary": train_test_row,
        "train_val_refit_test_metrics": final_test_m,
        "environment": {
            "python": sys.version.split()[0],
            "os": platform.platform(),
            "processor": platform.processor(),
        },
    }
    (ROOT / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== Final Train+Val Refit Test Metrics ===")
    print(pd.DataFrame([final_test_m])[["model", "accuracy", "fraud_precision", "fraud_recall", "fraud_f1", "roc_auc", "pr_auc"]].to_string(index=False))

    print("\n=== PHASE 12: Inference Performance Benchmark ===")
    df_bench = run_inference_benchmark(model_artifact_path, df_test, reports_dir)
    print(df_bench.to_string(index=False))


if __name__ == "__main__":
    main()
