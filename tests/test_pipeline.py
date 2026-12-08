"""Automated test suite covering all 13 Phase 14 verification categories."""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_validation import RANDOM_STATE, load_dataset
from src.preprocessing import clean_text, JobPostingFeatureFrameBuilder, build_feature_transformer


@pytest.fixture(scope="module")
def sample_df():
    return pd.DataFrame([
        {
            "title": "Data Entry Clerk - Earn $5000/week!!!",
            "company_profile": "",
            "description": "No experience needed! Send bank details via wire transfer to start from home.",
            "requirements": "",
            "benefits": "Unlimited earning potential",
            "salary_range": None,
            "employment_type": "Other",
            "required_experience": "Not Applicable",
            "required_education": "Unspecified",
            "telecommuting": 1,
            "has_company_logo": 0,
            "has_questions": 0,
            "fraudulent": 1,
        },
        {
            "title": "Senior Backend Engineer",
            "company_profile": "Established fintech founded in 2015 in New York building payments APIs.",
            "description": "Design scalable microservices in Python and Go, mentor junior engineers.",
            "requirements": "5+ years Python experience\nBS in Computer Science",
            "benefits": "Health insurance, 401k match, annual learning stipend",
            "salary_range": "120000-160000",
            "employment_type": "Full-time",
            "required_experience": "Mid-Senior level",
            "required_education": "Bachelor's Degree",
            "telecommuting": 0,
            "has_company_logo": 1,
            "has_questions": 1,
            "fraudulent": 0,
        },
        {
            "title": "Work From Home Typist URGENT",
            "company_profile": None,
            "description": "EARN MONEY FAST daily pay $2000/week click http://scam.example.com",
            "requirements": None,
            "benefits": None,
            "salary_range": "0-0",
            "employment_type": None,
            "required_experience": None,
            "required_education": None,
            "telecommuting": 1,
            "has_company_logo": 0,
            "has_questions": 0,
            "fraudulent": 1,
        },
        {
            "title": "Product Marketing Manager",
            "company_profile": "Enterprise SaaS company with 400 employees serving global retail clients.",
            "description": "Lead product positioning, customer research, and go-to-market launches.",
            "requirements": "3+ years B2B SaaS marketing\nStrong analytical writing",
            "benefits": "Medical, dental, 20 days PTO",
            "salary_range": "95000-125000",
            "employment_type": "Full-time",
            "required_experience": "Mid-Senior level",
            "required_education": "Bachelor's Degree",
            "telecommuting": 0,
            "has_company_logo": 1,
            "has_questions": 1,
            "fraudulent": 0,
        },
        {
            "title": "Payroll Assistant Remote",
            "company_profile": "",
            "description": "Process weekly payouts from home, unlimited earning potential!",
            "requirements": "",
            "benefits": "",
            "salary_range": "",
            "employment_type": "Part-time",
            "required_experience": "Entry level",
            "required_education": "High School or equivalent",
            "telecommuting": 1,
            "has_company_logo": 0,
            "has_questions": 0,
            "fraudulent": 1,
        },
        {
            "title": "Staff Data Scientist",
            "company_profile": "Healthcare analytics firm founded in 2012 in Boston.",
            "description": "Build predictive clinical risk models using Python and SQL.",
            "requirements": "MS/PhD in Statistics or CS\nExperience with scikit-learn",
            "benefits": "Full medical/vision, 401k, commuter stipend",
            "salary_range": "140000-180000",
            "employment_type": "Full-time",
            "required_experience": "Director",
            "required_education": "Master's Degree",
            "telecommuting": 0,
            "has_company_logo": 1,
            "has_questions": 1,
            "fraudulent": 0,
        },
    ])


def _fit_toy_pipeline(df):
    pipe = Pipeline([
        ("feat", build_feature_transformer("full_combined", max_features=100)),
        ("clf", LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE)),
    ])
    pipe.fit(df, df["fraudulent"].to_numpy())
    return pipe


# 1. Dataset loading
def test_01_dataset_loading():
    csv_path = ROOT / "data" / "fake_job_postings.csv"
    if not csv_path.exists():
        pytest.skip("Original EMSCAD CSV not present locally")
    df = load_dataset(csv_path)
    assert df.shape == (17880, 18)
    assert set(df["fraudulent"].unique()) == {0, 1}


# 2. Data preprocessing
def test_02_data_preprocessing_clean_text():
    raw = "<p>HELLO World!</p> Visit https://example.com #URL_abc123# Earn $5000!!!"
    assert clean_text(raw) == "hello world visit earn"
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


# 3. Missing-value handling
def test_03_missing_value_handling():
    builder = JobPostingFeatureFrameBuilder(include_engineered=True)
    row = {
        "title": "Test Role",
        "company_profile": None,
        "description": np.nan,
        "requirements": "",
        "benefits": None,
        "salary_range": None,
        "employment_type": np.nan,
        "required_experience": None,
        "required_education": "",
        "telecommuting": np.nan,
        "has_company_logo": None,
        "has_questions": "",
    }
    out = builder.transform([row])
    assert len(out) == 1
    assert out.loc[0, "company_profile_missing"] == 1
    assert out.loc[0, "requirements_missing"] == 1
    assert out.loc[0, "benefits_missing"] == 1
    assert out.loc[0, "salary_range_missing"] == 1
    assert out.loc[0, "employment_type"] == "Unspecified"
    assert out.loc[0, "telecommuting"] == 0


# 4. Text vectorization
def test_04_text_vectorization(sample_df):
    tx = build_feature_transformer("full_combined", max_features=200)
    X = tx.fit_transform(sample_df)
    assert X.shape[0] == len(sample_df)
    assert X.shape[1] > 20
    assert not np.isnan(X.toarray()).any()


# 5. Model training
def test_05_model_training(sample_df):
    pipe = _fit_toy_pipeline(sample_df)
    preds = pipe.predict(sample_df)
    assert set(preds).issubset({0, 1})
    assert len(preds) == len(sample_df)


# 6. Model serialization and loading
def test_06_model_serialization_and_loading(sample_df, tmp_path):
    pipe = _fit_toy_pipeline(sample_df)
    probs_before = pipe.predict_proba(sample_df)[:, 1]
    model_file = tmp_path / "test_pipe.joblib"
    joblib.dump(pipe, model_file)
    loaded = joblib.load(model_file)
    probs_after = loaded.predict_proba(sample_df)[:, 1]
    np.testing.assert_allclose(probs_before, probs_after, atol=1e-12)


# 7. Prediction output format
def test_07_prediction_output_format():
    import main
    res = main.predict_posting({"title": "Software Engineer", "description": "Build backend APIs."})
    assert set(res.keys()) >= {"prediction", "fraud_probability", "threshold_used"}
    assert res["prediction"] in {"FRAUDULENT", "LEGITIMATE"}
    assert isinstance(res["fraud_probability"], float)


# 8. Prediction probability range
def test_08_prediction_probability_range(sample_df):
    pipe = _fit_toy_pipeline(sample_df)
    probs = pipe.predict_proba(sample_df)[:, 1]
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    prod_pipe = joblib.load(ROOT / "final_fraud_pipeline.joblib")
    prod_probs = prod_pipe.predict_proba(sample_df)[:, 1]
    assert np.all((prod_probs >= 0.0) & (prod_probs <= 1.0))


# 9. Threshold-based classification
def test_09_threshold_based_classification():
    import main
    sample = {
        "title": "Data Entry Clerk - Earn $5000/week!!!",
        "company_profile": "",
        "description": "No experience needed! Send bank details via wire transfer today.",
        "requirements": "",
        "benefits": "Unlimited earning potential",
        "telecommuting": 1,
        "has_company_logo": 0,
        "has_questions": 0,
    }
    low_res = main.predict_posting(sample, threshold=0.01)
    high_res = main.predict_posting(sample, threshold=0.9999)
    assert low_res["prediction"] == "FRAUDULENT"
    assert high_res["prediction"] == "LEGITIMATE"
    assert low_res["fraud_probability"] == high_res["fraud_probability"]


# 10. API prediction endpoints
def test_10_api_prediction_endpoints():
    import main
    client = TestClient(main.app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "message" in r_root.json()

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    assert r_info.json()["default_threshold"] == pytest.approx(main.DEFAULT_THRESHOLD)

    r_pred = client.post("/predict", json={"title": "Senior Python Engineer", "company_profile": "Fintech Inc."})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["prediction"] in {"FRAUDULENT", "LEGITIMATE"}
    assert 0.0 <= body["fraud_probability"] <= 1.0


# 11. Invalid and empty input handling
def test_11_invalid_and_empty_input_handling():
    import main
    client = TestClient(main.app)

    assert client.post("/predict", json={"title": ""}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict?threshold=1.5", json={"title": "Engineer"}).status_code == 422
    assert client.post("/predict?threshold=-0.1", json={"title": "Engineer"}).status_code == 422
    assert client.post("/predict/batch", json={"postings": []}).status_code == 422

    # Minimal valid posting with all optional fields empty
    r_min = client.post("/predict", json={"title": "Software Engineer"})
    assert r_min.status_code == 200
    assert 0.0 <= r_min.json()["fraud_probability"] <= 1.0


# 12. Batch prediction
def test_12_batch_prediction():
    import main
    client = TestClient(main.app)
    payload = {
        "postings": [
            {"title": "Data Entry Work From Home Earn $5000/week", "telecommuting": 1, "has_company_logo": 0},
            {"title": "Senior Software Engineer", "company_profile": "Established SaaS firm", "has_company_logo": 1},
        ]
    }
    r_batch = client.post("/predict/batch", json=payload)
    assert r_batch.status_code == 200
    data = r_batch.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2
    for item in data["predictions"]:
        assert item["prediction"] in {"FRAUDULENT", "LEGITIMATE"}
        assert 0.0 <= item["fraud_probability"] <= 1.0


# 13. Reproducibility
def test_13_reproducibility(sample_df):
    p1 = _fit_toy_pipeline(sample_df).predict_proba(sample_df)[:, 1]
    p2 = _fit_toy_pipeline(sample_df).predict_proba(sample_df)[:, 1]
    np.testing.assert_array_equal(p1, p2)
