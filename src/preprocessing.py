"""Leakage-free preprocessing and feature engineering pipelines for job postings."""

import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education"]
BIN_COLS = ["telecommuting", "has_company_logo", "has_questions"]

SUSPICIOUS_SALARY_RE = re.compile(
    r"(?:\$\s?\d{3,5}\s*(?:/|per)\s*(?:wk|week|day|hr|hour)|"
    r"\bearn\s+(?:up\s+to\s+)?\$?\d+|"
    r"unlimited\s+earning|"
    r"wire\s+transfer|"
    r"make\s+money\s+(?:fast|from\s+home)|"
    r"\bweekly\s+pay\b)",
    re.IGNORECASE,
)
URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|#URL_[A-Za-z0-9]+#)", re.IGNORECASE)
EMAIL_PHONE_RE = re.compile(
    r"(?:#EMAIL_[A-Za-z0-9]+#|#PHONE_[A-Za-z0-9]+#|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b)",
    re.IGNORECASE,
)


def clean_text(text) -> str:
    """Clean free text: strip HTML/URLs, lowercase, keep alpha tokens, collapse spaces."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+|#URL_\S+#|#EMAIL_\S+#|#PHONE_\S+#", " ", s)
    s = s.lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _safe_str(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val)


def _is_missing_val(val) -> int:
    s = _safe_str(val).strip()
    return int(len(s) == 0 or s.lower() in {"nan", "none", "unspecified"})


def _safe_bin(val) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    if isinstance(val, str) and not val.strip():
        return 0
    try:
        return int(bool(int(float(val))))
    except (TypeError, ValueError):
        return int(str(val).strip().lower() in {"true", "yes", "1"})


class JobPostingFeatureFrameBuilder(BaseEstimator, TransformerMixin):
    """
    Deterministic stateless feature extractor transforming raw job posting DataFrame
    (or list of dicts) into cleaned text + structured/engineered numeric & categorical columns.
    All features depend purely on individual posting fields (zero target or cross-row leakage).
    """

    def __init__(self, include_engineered: bool = True):
        self.include_engineered = include_engineered

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, dict):
            df = pd.DataFrame([X])
        elif isinstance(X, list):
            df = pd.DataFrame(X)
        else:
            df = X.copy()

        n = len(df)
        def _col_str(name: str, default: str = "") -> pd.Series:
            if name not in df.columns:
                return pd.Series([default] * n, index=df.index, dtype=object)
            s = df[name].fillna(default).astype(str)
            return s.where(~s.str.lower().isin({"nan", "none"}), default)

        title = _col_str("title", "")
        company = _col_str("company_profile", "")
        desc = _col_str("description", "")
        reqs = _col_str("requirements", "")
        benefits = _col_str("benefits", "")
        salary = _col_str("salary_range", "")

        emp = _col_str("employment_type", "Unspecified").replace("", "Unspecified")
        exp = _col_str("required_experience", "Unspecified").replace("", "Unspecified")
        edu = _col_str("required_education", "Unspecified").replace("", "Unspecified")

        def _col_bin(name: str) -> pd.Series:
            if name not in df.columns:
                return pd.Series(np.zeros(n, dtype=int), index=df.index)
            return df[name].map(_safe_bin).astype(int)

        raw_combined = (title + " " + company + " " + desc + " " + reqs + " " + benefits).tolist()
        cleaned_list = [clean_text(t) for t in raw_combined]
        words_list = [c.split() for c in cleaned_list]

        out = pd.DataFrame(
            {
                "full_text": cleaned_list,
                "raw_text": raw_combined,
                "telecommuting": _col_bin("telecommuting").to_numpy(),
                "has_company_logo": _col_bin("has_company_logo").to_numpy(),
                "has_questions": _col_bin("has_questions").to_numpy(),
                "company_profile_missing": (company.str.strip().str.len() == 0).astype(int).to_numpy(),
                "requirements_missing": (reqs.str.strip().str.len() == 0).astype(int).to_numpy(),
                "benefits_missing": (benefits.str.strip().str.len() == 0).astype(int).to_numpy(),
                "salary_range_missing": (salary.str.strip().str.len() == 0).astype(int).to_numpy(),
                "text_len": [len(c) for c in cleaned_list],
                "word_count": [len(w) for w in words_list],
                "employment_type": emp.to_numpy(),
                "required_experience": exp.to_numpy(),
                "required_education": edu.to_numpy(),
            }
        )

        if self.include_engineered:
            title_desc_s = title + " " + desc
            alpha_counts = title_desc_s.str.count(r"[A-Za-z]").to_numpy()
            upper_counts = title_desc_s.str.count(r"[A-Z]").to_numpy()
            caps_ratio = np.where(alpha_counts > 0, np.round(upper_counts / np.maximum(alpha_counts, 1), 4), 0.0)
            all_caps_words = title_desc_s.str.count(r"\b[A-Z]{3,}\b").to_numpy()
            excl_count = title_desc_s.str.count("!").to_numpy()

            sal_text_s = title + " " + desc + " " + benefits + " " + salary
            sal_suspicious = sal_text_s.str.contains(SUSPICIOUS_SALARY_RE, regex=True).astype(int).to_numpy()
            sal_malformed = []
            for s_val in salary.tolist():
                st = s_val.strip()
                if not st:
                    sal_malformed.append(0)
                else:
                    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", st)
                    if m:
                        lo, hi = int(m.group(1)), int(m.group(2))
                        sal_malformed.append(int(lo <= 0 or hi < lo or hi > 1_000_000))
                    else:
                        sal_malformed.append(1)

            req_lines = [
                len([ln for ln in re.split(r"[\n•;*]+", r) if ln.strip()]) if r.strip() else 0
                for r in reqs.tolist()
            ]
            raw_s = pd.Series(raw_combined)
            url_counts = raw_s.str.count(URL_RE).to_numpy()
            contact_counts = raw_s.str.count(EMAIL_PHONE_RE).to_numpy()

            out["desc_len"] = desc.str.strip().str.len().to_numpy()
            out["company_profile_len"] = company.str.strip().str.len().to_numpy()
            out["req_len"] = reqs.str.strip().str.len().to_numpy()
            out["num_requirements_items"] = req_lines
            out["benefits_len"] = benefits.str.strip().str.len().to_numpy()
            out["employment_type_missing"] = (emp == "Unspecified").astype(int).to_numpy()
            out["required_experience_missing"] = (exp == "Unspecified").astype(int).to_numpy()
            out["required_education_missing"] = (edu == "Unspecified").astype(int).to_numpy()
            out["missing_field_count"] = (
                out["company_profile_missing"]
                + out["requirements_missing"]
                + out["benefits_missing"]
                + out["salary_range_missing"]
                + out["employment_type_missing"]
            )
            out["caps_ratio"] = caps_ratio
            out["all_caps_words"] = all_caps_words
            out["exclamation_count"] = excl_count
            out["url_count"] = url_counts
            out["contact_info_count"] = contact_counts
            out["suspicious_salary_indicator"] = sal_suspicious
            out["malformed_salary_indicator"] = sal_malformed
            out["avg_word_len"] = [round(sum(len(w) for w in ws) / len(ws), 4) if ws else 0.0 for ws in words_list]
            out["title_len"] = title.str.strip().str.len().to_numpy()

        return out


BASE_NUM_COLS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
    "company_profile_missing",
    "requirements_missing",
    "benefits_missing",
    "salary_range_missing",
    "text_len",
    "word_count",
]

ENGINEERED_NUM_COLS = BASE_NUM_COLS + [
    "desc_len",
    "company_profile_len",
    "req_len",
    "num_requirements_items",
    "benefits_len",
    "employment_type_missing",
    "required_experience_missing",
    "required_education_missing",
    "missing_field_count",
    "caps_ratio",
    "all_caps_words",
    "exclamation_count",
    "url_count",
    "contact_info_count",
    "suspicious_salary_indicator",
    "malformed_salary_indicator",
    "avg_word_len",
    "title_len",
]


def build_column_transformer(
    mode: str = "full_combined",
    ngram_range: tuple = (1, 2),
    max_features: int = 10000,
    use_char_ngrams: bool = False,
    scaler_type: str = "minmax",
) -> ColumnTransformer:
    """Build only the stateful ColumnTransformer (expects pre-extracted feature frame)."""
    scaler = MinMaxScaler() if scaler_type == "minmax" else StandardScaler(with_mean=False)
    transformers = []

    if mode != "structured_only":
        word_tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words="english",
            min_df=3,
            sublinear_tf=True,
        )
        transformers.append(("word_tfidf", word_tfidf, "full_text"))

        if use_char_ngrams:
            char_tfidf = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=5000,
                min_df=5,
                sublinear_tf=True,
            )
            transformers.append(("char_tfidf", char_tfidf, "full_text"))

    if mode == "tfidf_plus_base_struct":
        transformers.append(("num", scaler, BASE_NUM_COLS))
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS))
    elif mode == "text_plus_fraud_indicators":
        indicator_cols = [c for c in ENGINEERED_NUM_COLS if c not in {"text_len", "word_count"}]
        transformers.append(("num", scaler, indicator_cols))
    elif mode in {"structured_only", "full_combined"}:
        transformers.append(("num", scaler, ENGINEERED_NUM_COLS))
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS))

    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=1.0)


def build_feature_transformer(
    mode: str = "full_combined",
    ngram_range: tuple = (1, 2),
    max_features: int = 10000,
    use_char_ngrams: bool = False,
    scaler_type: str = "minmax",
) -> Pipeline:
    """
    Build a leakage-free sklearn feature extraction pipeline for ablation & modeling.
    Modes:
      - 'tfidf_only': TF-IDF word features only
      - 'structured_only': base + engineered structured features only
      - 'tfidf_plus_base_struct': baseline notebook feature set (TF-IDF + 9 num + 3 OHE)
      - 'text_plus_fraud_indicators': TF-IDF + fraud/missingness indicators (no OHE)
      - 'full_combined': TF-IDF (word [+ optional char]) + all engineered structured + OHE
    """
    include_eng = mode in {"structured_only", "text_plus_fraud_indicators", "full_combined"}
    col_tx = build_column_transformer(
        mode=mode,
        ngram_range=ngram_range,
        max_features=max_features,
        use_char_ngrams=use_char_ngrams,
        scaler_type=scaler_type,
    )
    return Pipeline([
        ("extract", JobPostingFeatureFrameBuilder(include_engineered=include_eng)),
        ("features", col_tx),
    ])


def get_feature_names_from_pipeline(feature_pipe: Pipeline) -> list[str]:
    """Extract ordered human-readable feature names from a fitted build_feature_transformer pipeline."""
    col_tx = feature_pipe.named_steps["features"]
    names = []
    for name, trans, cols in col_tx.transformers_:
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
