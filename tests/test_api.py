"""FastAPI endpoint, input validation, and audit logging tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app
from src.db import count_rows

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["synthetic_data_only"] is True
    assert "governance_notice" in body
    assert body["models"]["loaded"] is True


def test_predict_fraud_valid_and_audit_logged() -> None:
    before = count_rows()["audit_events"]
    payload = {
        "transaction_id": "TX-TEST-001",
        "customer_id": "CUST-TEST-001",
        "timestamp": "2026-06-15T02:30:00+00:00",
        "amount": 5500.0,
        "channel": "wire",
        "merchant_category": "crypto",
        "location_change": 1,
        "prior_count": 0,
    }
    resp = client.post("/predict/fraud", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["alert_band"] in {"LOW", "MEDIUM", "HIGH"}
    assert len(body["reason_indicators"]) >= 1
    assert body["human_review_required"] is True
    assert body["audit_event_id"].startswith("AUD-")
    assert count_rows()["audit_events"] == before + 1


def test_predict_fraud_validation_rejects_bad_input() -> None:
    bad_payload = {
        "amount": -100.0,
        "channel": "invalid_channel",
        "merchant_category": "crypto",
        "location_change": 5,
        "prior_count": -1,
    }
    resp = client.post("/predict/fraud", json=bad_payload)
    assert resp.status_code == 422


def test_predict_credit_valid() -> None:
    payload = {
        "applicant_id": "APP-TEST-001",
        "income": 72000.0,
        "debt": 28000.0,
        "loan_amount": 18000.0,
        "tenure": 36,
        "repayment_history": 0.72,
    }
    resp = client.post("/predict/credit", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["review_recommendation"] in {
        "STANDARD_REVIEW_APPROVE_ELIGIBLE",
        "ENHANCED_MANUAL_REVIEW",
        "SENIOR_UNDERWRITER_REVIEW",
    }
    assert body["human_review_required"] is True
    assert len(body["risk_factors"]) >= 1


def test_ask_policy_in_scope_and_out_of_scope() -> None:
    in_scope = client.post(
        "/ask",
        json={"question": "What is the maximum DTI ratio for streamlined personal loan underwriting?"},
    )
    assert in_scope.status_code == 200
    b1 = in_scope.json()
    assert b1["status"] == "grounded"
    assert len(b1["sources"]) >= 1
    assert any(s["doc_id"] == "POL-UND-001" for s in b1["sources"])

    out_scope = client.post(
        "/ask",
        json={"question": "Who won the FIFA World Cup finals in 2026?"},
    )
    assert out_scope.status_code == 200
    b2 = out_scope.json()
    assert b2["status"] == "insufficient_evidence"
    assert b2["sources"] == []
