from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _test_settings(tmp_path: Path) -> Settings:
    csv_path = Path(__file__).resolve().parent.parent / "datasets" / "insurance_policies.csv"
    return Settings(
        app_name="insurance-premium-actuarial-api",
        app_env="test",
        host="127.0.0.1",
        port=8081,
        log_level="INFO",
        dataset_csv_path=str(csv_path),
        db_path=str(tmp_path / "ins_test.db"),
        api_key="test-actuarial-key-2026",
        session_secret="test-actuarial-hmac-secret-2026",
        cors_origins=("http://localhost:8081",),
    )


def test_5fold_cv_rmsle_and_actuarial_underwriting_flow(tmp_path: Path) -> None:
    app = create_app(_test_settings(tmp_path))
    headers = {"X-API-Key": "test-actuarial-key-2026"}

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["model_trained"] is True
        assert ready.json()["dataset_policies"] == 360

        assert client.get("/api/model-metrics").status_code == 401

        metrics = client.get("/api/model-metrics", headers=headers)
        assert metrics.status_code == 200
        assert metrics.json()["metrics"]["cv_rmsle"] < 0.25

        high_q = client.post(
            "/api/quote",
            headers=headers,
            json={
                "age": 58,
                "annual_income": 125000,
                "credit_score": 540,
                "previous_claims": 4,
                "health_score": 32,
                "policy_type": "Premium",
                "smoking_status": "Yes",
            },
        )
        assert high_q.status_code == 200
        high_body = high_q.json()
        assert high_body["risk_tier"] == "HIGH_RISK"
        quote_id = high_body["quote_id"]

        pref_q = client.post(
            "/api/quote",
            headers=headers,
            json={
                "age": 31,
                "annual_income": 62000,
                "credit_score": 790,
                "previous_claims": 0,
                "health_score": 88,
                "policy_type": "Basic",
                "smoking_status": "No",
            },
        )
        assert pref_q.status_code == 200
        assert pref_q.json()["predicted_premium"] < high_body["predicted_premium"]

        bind_res = client.patch(
            f"/api/quotes/{quote_id}",
            headers=headers,
            json={"status": "BOUND"},
        )
        assert bind_res.status_code == 200
        assert bind_res.json()["status"] == "BOUND"

        list_res = client.get("/api/quotes", headers=headers)
        assert list_res.status_code == 200
        assert list_res.json()["counts"]["bound_policies"] == 1
