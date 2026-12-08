"""Phase 2: Dataset loading, validation, deduplication audit, and reproducible splitting."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

RANDOM_STATE = 42
TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education"]
BIN_COLS = ["telecommuting", "has_company_logo", "has_questions"]


def load_dataset(csv_path: str | Path = "data/fake_job_postings.csv") -> pd.DataFrame:
    """Load EMSCAD job posting dataset and validate required columns."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path.resolve()}. "
            "Download EMSCAD fake_job_postings.csv and place it at data/fake_job_postings.csv."
        )
    df = pd.read_csv(path)
    required = set(TEXT_FIELDS + CAT_COLS + BIN_COLS + ["salary_range", "fraudulent"])
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")
    return df


def compute_text_signature(df: pd.DataFrame) -> pd.Series:
    """Compute a normalized MD5 signature of the concatenated free-text fields."""
    combined = (
        df[TEXT_FIELDS]
        .fillna("")
        .agg(" ".join, axis=1)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return combined.apply(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest())


def validate_dataset(df: pd.DataFrame, out_json: str | Path | None = None) -> dict:
    """Audit missing values, duplicates, label conflicts, class imbalance, and text lengths."""
    n_rows, n_cols = df.shape
    fraud_counts = df["fraudulent"].value_counts().to_dict()
    fraud_rate = float(df["fraudulent"].mean())

    missing_summary = {
        col: {
            "missing_count": int(df[col].isnull().sum()),
            "missing_pct": round(float(df[col].isnull().mean() * 100), 2),
        }
        for col in df.columns
    }

    cols_no_id = [c for c in df.columns if c != "job_id"]
    exact_row_dupes = int(df.duplicated(subset=cols_no_id).sum())
    exact_text_dupes = int(df.fillna("").duplicated(subset=TEXT_FIELDS).sum())
    exact_title_desc_dupes = int(df.fillna("").duplicated(subset=["title", "description"]).sum())

    text_sig = compute_text_signature(df)
    normalized_text_dupes = int(text_sig.duplicated().sum())

    # Label consistency across duplicate text
    tmp = pd.DataFrame({"sig": text_sig, "fraudulent": df["fraudulent"]})
    inconsistent_text_groups = int((tmp.groupby("sig")["fraudulent"].nunique() > 1).sum())

    # Categorical summary
    cat_summary = {}
    for col in CAT_COLS + ["industry", "function"]:
        if col in df.columns:
            cat_summary[col] = {
                "unique_non_null": int(df[col].nunique(dropna=True)),
                "missing_count": int(df[col].isnull().sum()),
            }

    # Text length stats by class
    desc_len = df["description"].fillna("").str.len()
    text_len_stats = {
        "legit_desc_mean_chars": round(float(desc_len[df["fraudulent"] == 0].mean()), 1),
        "legit_desc_median_chars": round(float(desc_len[df["fraudulent"] == 0].median()), 1),
        "fraud_desc_mean_chars": round(float(desc_len[df["fraudulent"] == 1].mean()), 1),
        "fraud_desc_median_chars": round(float(desc_len[df["fraudulent"] == 1].median()), 1),
    }

    summary = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "class_distribution": {str(k): int(v) for k, v in fraud_counts.items()},
        "fraud_rate_pct": round(fraud_rate * 100, 2),
        "imbalance_ratio": round(float(fraud_counts.get(0, 0) / max(fraud_counts.get(1, 1), 1)), 2),
        "exact_row_dupes_excl_id": exact_row_dupes,
        "exact_text_dupes": exact_text_dupes,
        "normalized_text_dupes": normalized_text_dupes,
        "exact_title_desc_dupes": exact_title_desc_dupes,
        "inconsistent_labels_on_duplicate_text": inconsistent_text_groups,
        "missing_values": missing_summary,
        "categorical_summary": cat_summary,
        "text_length_stats": text_len_stats,
    }

    if out_json is not None:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def get_standard_splits(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """
    Create deterministic 3-way stratified split:
      - test: 20% (exact same split as original notebook: test_size=0.2, random_state=42)
      - train_val: 80%, further split 80/20 into train (64%) and val (16%).
    Test set is untouched during model/hyperparameter/threshold selection.
    """
    y = df["fraudulent"].astype(int)
    idx_all = df.index.to_numpy()

    idx_train_val, idx_test = train_test_split(
        idx_all, test_size=0.20, stratify=y, random_state=random_state
    )
    idx_train, idx_val = train_test_split(
        idx_train_val,
        test_size=0.20,
        stratify=y.loc[idx_train_val],
        random_state=random_state,
    )

    return {
        "train_idx": idx_train,
        "val_idx": idx_val,
        "train_val_idx": idx_train_val,
        "test_idx": idx_test,
    }


def get_group_deduplicated_splits(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """
    Create a duplicate-free holdout split where NO identical normalized posting text
    appears across train and test sets. Uses StratifiedGroupKFold (n_splits=5) on text hash.
    """
    groups = compute_text_signature(df)
    y = df["fraudulent"].astype(int).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(df, y, groups=groups))
    return df.index.to_numpy()[train_idx], df.index.to_numpy()[test_idx]
