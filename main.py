from pathlib import Path
import json
import joblib
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
PIPELINE_PATH = ROOT / "final_fraud_pipeline.joblib"
METADATA_PATH = ROOT / "model_metadata.json"

if METADATA_PATH.exists():
    MODEL_METADATA = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    DEFAULT_THRESHOLD = float(MODEL_METADATA.get("selected_threshold", 0.35))
    MODEL_NAME = str(MODEL_METADATA.get("selected_model_name", "LightGBM_Tuned"))
else:
    MODEL_METADATA = {}
    DEFAULT_THRESHOLD = 0.5
    MODEL_NAME = "LogisticRegression_Baseline"

pipeline = joblib.load(PIPELINE_PATH)

app = FastAPI(title="Fake Job Posting Detection API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class JobPosting(BaseModel):
    title: str = Field(..., min_length=1, description="Job title (required)")
    company_profile: str = ""
    description: str = ""
    requirements: str = ""
    benefits: str = ""

    telecommuting: int = Field(0, ge=0, le=1)
    has_company_logo: int = Field(0, ge=0, le=1)
    has_questions: int = Field(0, ge=0, le=1)

    employment_type: str = "Unspecified"
    required_experience: str = "Unspecified"
    required_education: str = "Unspecified"
    salary_range: str | None = None


class BatchJobPostings(BaseModel):
    postings: list[JobPosting] = Field(..., min_length=1, description="Non-empty list of job postings")


def predict_posting(posting: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
    proba = float(pipeline.predict_proba([posting])[0, 1])
    label = "FRAUDULENT" if proba >= threshold else "LEGITIMATE"
    return {
        "prediction": label,
        "fraud_probability": round(proba, 4),
        "threshold_used": round(float(threshold), 4),
    }


def predict_postings_batch(postings: list[dict], threshold: float = DEFAULT_THRESHOLD) -> list[dict]:
    probs = pipeline.predict_proba(postings)[:, 1]
    results = []
    for proba in probs:
        p = float(proba)
        label = "FRAUDULENT" if p >= threshold else "LEGITIMATE"
        results.append({
            "prediction": label,
            "fraud_probability": round(p, 4),
            "threshold_used": round(float(threshold), 4),
        })
    return results


@app.get("/")
def home():
    return {
        "message": "Fake Job Posting Detection API is running",
        "model": MODEL_NAME,
        "default_threshold": DEFAULT_THRESHOLD,
    }


@app.get("/model-info")
def model_info():
    return {
        "model": MODEL_NAME,
        "default_threshold": DEFAULT_THRESHOLD,
        "metadata": MODEL_METADATA,
    }


@app.post("/predict")
def predict(
    posting: JobPosting,
    threshold: float = Query(
        DEFAULT_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Probability cutoff for FRAUDULENT label",
    ),
):
    return predict_posting(posting.model_dump(), threshold)


@app.post("/predict/batch")
def predict_batch(
    payload: BatchJobPostings,
    threshold: float = Query(
        DEFAULT_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Probability cutoff for FRAUDULENT label",
    ),
):
    rows = [p.model_dump() for p in payload.postings]
    return {
        "predictions": predict_postings_batch(rows, threshold),
        "count": len(rows),
        "threshold_used": round(float(threshold), 4),
    }
