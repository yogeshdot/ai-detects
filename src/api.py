"""FastAPI serving layer for the Unified AI Banking Risk & Policy Co-Pilot.

Endpoints:
- GET  /health           Service readiness & loaded model metadata
- POST /predict/fraud    Risk score, alert band, explainable reason indicators
- POST /predict/credit   Default probability & underwriting review recommendation
- POST /ask              Grounded RAG policy answer with citations or insufficient-evidence

STRICT GOVERNANCE:
- Advisory-only human-in-the-loop outputs. Never auto-blocks or auto-rejects.
- Logs PII-free advisory records to SQL `audit_events`.
"""
BASE_DIR = Path(__file__).resolve().parent.parent
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config.settings import (
    FRAUD_CHANNELS,
    FRAUD_MERCHANT_CATEGORIES,
    GOVERNANCE_NOTICE,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.db import count_rows, init_db, log_audit_event
from src.features import engineer_credit_features, engineer_fraud_features
from src.rag import get_rag_assistant
from src.train_credit import generate_credit_reason_factors, map_credit_recommendation
from src.train_fraud import generate_fraud_reason_indicators, map_fraud_alert_band
from pathlib import Path
from fastapi.responses import HTMLResponse


# ---------------------------------------------------------------------------
# Pydantic Request / Response Schemas (strict input validation)
# ---------------------------------------------------------------------------
class FraudRequest(BaseModel):
    transaction_id: str | None = Field(default="TX-SIM-001", description="Synthetic transaction reference ID")
    customer_id: str | None = Field(default="CUST-00001", description="Synthetic customer ID (never PII)")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp",
    )
    amount: float = Field(..., gt=0, le=1_000_000, description="Transaction amount in USD")
    channel: Literal["online", "pos", "atm", "wire", "mobile"]
    merchant_category: Literal[
        "grocery", "retail", "travel", "crypto", "electronics", "dining", "utility", "gaming"
    ]
    location_change: int = Field(..., ge=0, le=1, description="1 if location changed vs. prior baseline, else 0")
    prior_count: int = Field(..., ge=0, le=100_000, description="Strictly causal count of earlier customer transactions")


class FraudResponse(BaseModel):
    transaction_id: str
    risk_score: float
    alert_band: Literal["LOW", "MEDIUM", "HIGH"]
    reason_indicators: list[str]
    model_used: str
    audit_event_id: str
    human_review_required: bool = True
    governance_notice: str = GOVERNANCE_NOTICE


class CreditRequest(BaseModel):
    applicant_id: str | None = Field(default="APP-SIM-001", description="Synthetic applicant ID (never PII)")
    income: float = Field(..., gt=0, le=10_000_000, description="Annual gross income in USD")
    debt: float = Field(..., ge=0, le=10_000_000, description="Total existing debt in USD")
    loan_amount: float = Field(..., gt=0, le=5_000_000, description="Requested loan amount in USD")
    tenure: int = Field(..., ge=6, le=120, description="Loan tenure in months")
    repayment_history: float = Field(..., ge=0.0, le=1.0, description="Historical repayment reliability score [0, 1]")


class CreditResponse(BaseModel):
    applicant_id: str
    default_probability: float
    review_recommendation: Literal[
        "STANDARD_REVIEW_APPROVE_ELIGIBLE",
        "ENHANCED_MANUAL_REVIEW",
        "SENIOR_UNDERWRITER_REVIEW",
    ]
    risk_factors: list[str]
    model_used: str
    audit_event_id: str
    human_review_required: bool = True
    governance_notice: str = GOVERNANCE_NOTICE


class PolicyAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000, description="Banking policy question")
    top_k: int = Field(default=4, ge=1, le=8)


class PolicySource(BaseModel):
    doc_id: str
    title: str
    category: str
    effective_date: str
    version: str
    relevance_score: float
    excerpt: str


class PolicyAskResponse(BaseModel):
    status: Literal["grounded", "insufficient_evidence"]
    answer: str
    confidence: float
    sources: list[PolicySource]
    retriever_backend: str
    audit_event_id: str
    human_review_required: bool = True
    governance_notice: str = GOVERNANCE_NOTICE


# ---------------------------------------------------------------------------
# Lazy Model Registry
# ---------------------------------------------------------------------------
class ModelRegistry:
    def __init__(self) -> None:
        self.fraud_prep = None
        self.fraud_model = None
        self.fraud_model_name = "unloaded"
        self.fraud_is_keras = False
        self.credit_prep = None
        self.credit_model = None
        self.credit_model_name = "unloaded"
        self.loaded = False

    def load(self) -> None:
        init_db()
        fraud_eval_path = REPORTS_DIR / "fraud_evaluation.json"
        credit_eval_path = REPORTS_DIR / "credit_evaluation.json"

        # Fraud champion
        self.fraud_prep = joblib.load(MODELS_DIR / "fraud_preprocessor.joblib")
        fraud_champ = "xgboost"
        if fraud_eval_path.exists():
            fraud_meta = json.loads(fraud_eval_path.read_text(encoding="utf-8"))
            fraud_champ = fraud_meta.get("champion_model", "xgboost")

        fraud_path_map = {
            "logistic_regression": MODELS_DIR / "fraud_logreg.joblib",
            "xgboost": MODELS_DIR / "fraud_xgboost.joblib",
            "neural_network": MODELS_DIR / "fraud_nn.joblib",
        }
        keras_path = MODELS_DIR / "fraud_nn.keras"
        if fraud_champ == "neural_network" and keras_path.exists():
            import tensorflow as tf  # type: ignore

            self.fraud_model = tf.keras.models.load_model(keras_path)
            self.fraud_is_keras = True
            self.fraud_model_name = "neural_network_keras"
        else:
            p = fraud_path_map.get(fraud_champ, MODELS_DIR / "fraud_xgboost.joblib")
            if not p.exists():
                p = MODELS_DIR / "fraud_xgboost.joblib"
            self.fraud_model = joblib.load(p)
            self.fraud_is_keras = False
            self.fraud_model_name = fraud_champ

        # Credit champion
        self.credit_prep = joblib.load(MODELS_DIR / "credit_preprocessor.joblib")
        credit_champ = "xgboost"
        if credit_eval_path.exists():
            credit_meta = json.loads(credit_eval_path.read_text(encoding="utf-8"))
            credit_champ = credit_meta.get("champion_model", "xgboost")

        cp = (
            MODELS_DIR / "credit_logreg.joblib"
            if credit_champ == "logistic_regression"
            else MODELS_DIR / "credit_xgboost.joblib"
        )
        self.credit_model = joblib.load(cp)
        self.credit_model_name = credit_champ
        self.loaded = True

    def ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def predict_fraud_prob(self, payload: dict[str, Any]) -> float:
        self.ensure_loaded()
        df = pd.DataFrame([payload])
        feats = engineer_fraud_features(df)
        X = self.fraud_prep.transform(feats)
        if self.fraud_is_keras:
            prob = float(self.fraud_model.predict(X, verbose=0).ravel()[0])
        else:
            prob = float(self.fraud_model.predict_proba(X)[0, 1])
        return float(np.clip(prob, 0.0, 1.0))

    def predict_credit_prob(self, payload: dict[str, Any]) -> float:
        self.ensure_loaded()
        df = pd.DataFrame([payload])
        feats = engineer_credit_features(df)
        X = self.credit_prep.transform(feats)
        prob = float(self.credit_model.predict_proba(X)[0, 1])
        return float(np.clip(prob, 0.0, 1.0))


registry = ModelRegistry()

app = FastAPI(
    title="Unified AI Banking Risk & Policy Co-Pilot",
    description=(
        "Industry simulation prototype providing advisory-only fraud screening, "
        "credit default estimation, and grounded policy Q&A with human-in-the-loop review."
    ),
    version="1.0.0",
)


@app.on_event("startup")
def _startup() -> None:
    try:
        registry.load()
        get_rag_assistant()
    except Exception:
        # Health endpoint will report not-ready until artifacts exist
        pass


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return service readiness, loaded model metadata, and DB row counts."""
    models_ready = registry.loaded
    if not models_ready:
        try:
            registry.load()
            models_ready = True
        except Exception:
            models_ready = False

    try:
        rag = get_rag_assistant()
        rag_ready = len(rag.chunks) > 0
        rag_info = {
            "backend": rag.backend,
            "indexed_documents": len(rag.documents),
            "indexed_chunks": len(rag.chunks),
        }
    except Exception:
        rag_ready = False
        rag_info = {}

    db_counts: dict[str, int] = {}
    try:
        db_counts = count_rows()
    except Exception:
        pass

    return {
        "status": "ready" if (models_ready and rag_ready) else "degraded",
        "mode": "advisory_human_in_the_loop_prototype",
        "synthetic_data_only": True,
        "models": {
            "fraud_champion": registry.fraud_model_name,
            "credit_champion": registry.credit_model_name,
            "loaded": models_ready,
        },
        "rag": rag_info,
        "database_rows": db_counts,
        "allowed_channels": FRAUD_CHANNELS,
        "allowed_merchants": FRAUD_MERCHANT_CATEGORIES,
        "governance_notice": GOVERNANCE_NOTICE,
    }


@app.post("/predict/fraud", response_model=FraudResponse)
def predict_fraud(req: FraudRequest) -> FraudResponse:
    """Flag a synthetic transaction with risk score, alert band, and reason indicators."""
    try:
        payload = req.model_dump()
        risk_score = round(registry.predict_fraud_prob(payload), 4)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Fraud model unavailable: {exc}") from exc

    alert_band = map_fraud_alert_band(risk_score)
    reasons = generate_fraud_reason_indicators(payload, risk_score)

    event_id = log_audit_event(
        endpoint="/predict/fraud",
        event_type="fraud_screen",
        model_name=registry.fraud_model_name,
        model_version="1.0.0",
        input_reference_id=req.transaction_id or "TX-SIM",
        risk_or_confidence=risk_score,
        advisory_outcome=f"{alert_band}_ALERT",
        metadata={
            "channel": req.channel,
            "merchant_category": req.merchant_category,
            "location_change": req.location_change,
            "prior_count": req.prior_count,
        },
    )

    return FraudResponse(
        transaction_id=req.transaction_id or "TX-SIM",
        risk_score=risk_score,
        alert_band=alert_band,  # type: ignore[arg-type]
        reason_indicators=reasons,
        model_used=registry.fraud_model_name,
        audit_event_id=event_id,
    )


@app.post("/predict/credit", response_model=CreditResponse)
def predict_credit(req: CreditRequest) -> CreditResponse:
    """Estimate loan default probability and provide underwriting review guidance."""
    try:
        payload = req.model_dump()
        prob = round(registry.predict_credit_prob(payload), 4)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Credit model unavailable: {exc}") from exc

    recommendation = map_credit_recommendation(prob)
    factors = generate_credit_reason_factors(payload)

    event_id = log_audit_event(
        endpoint="/predict/credit",
        event_type="credit_review",
        model_name=registry.credit_model_name,
        model_version="1.0.0",
        input_reference_id=req.applicant_id or "APP-SIM",
        risk_or_confidence=prob,
        advisory_outcome=recommendation,
        metadata={
            "dti_ratio": round(req.debt / req.income, 4),
            "lti_ratio": round(req.loan_amount / req.income, 4),
            "tenure": req.tenure,
        },
    )

    return CreditResponse(
        applicant_id=req.applicant_id or "APP-SIM",
        default_probability=prob,
        review_recommendation=recommendation,  # type: ignore[arg-type]
        risk_factors=factors,
        model_used=registry.credit_model_name,
        audit_event_id=event_id,
    )


@app.post("/ask", response_model=PolicyAskResponse)
def ask_policy(req: PolicyAskRequest) -> PolicyAskResponse:
    """Answer banking policy questions from indexed corpus with exact source citations."""
    rag = get_rag_assistant()
    result = rag.ask(req.question, top_k=req.top_k)

    event_id = log_audit_event(
        endpoint="/ask",
        event_type="policy_query",
        model_name=result["retriever_backend"],
        model_version="1.0.0",
        input_reference_id="POLICY-QA",
        risk_or_confidence=result["confidence"],
        advisory_outcome=result["status"].upper(),
        metadata={
            "source_doc_ids": [s["doc_id"] for s in result["sources"]],
            "question_length": len(req.question),
        },
    )

    return PolicyAskResponse(
        status=result["status"],
        answer=result["answer"],
        confidence=result["confidence"],
        sources=[PolicySource(**s) for s in result["sources"]],
        retriever_backend=result["retriever_backend"],
        audit_event_id=event_id,
    )
@app.get("/", response_class=HTMLResponse)
def root():
    html_path = BASE_DIR / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")
