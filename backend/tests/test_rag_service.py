#The rag service's http layer: token check, payload check, and bedrock errors mapped to retryable status codes.
#run_pipeline is stubbed, so no bedrock calls and no db reads. Importing the service does load the sentence
#transformer, so this one is a few seconds slower than test_flow
import anthropic
import httpx
import pytest

pytest.importorskip("sentence_transformers")


@pytest.fixture
def svc(monkeypatch):
    monkeypatch.setenv("INTERNAL_TOKEN", "secret")
    #create_engine is lazy, this never connects
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://u:p@localhost:1/none")
    from backend.common import config
    config.get_settings.cache_clear()
    from fastapi.testclient import TestClient
    from backend.rag_service import main
    yield main, TestClient(main.app)
    config.get_settings.cache_clear()


BODY = {"job_id": "j1", "metrics": {"Cadence": 2.8},
        "intake": {"profile": {"sex": "male", "age": 25, "height_m": 1.78, "mass_kg": 70, "speed_kmh": 10}}}


def test_token_required(svc):
    main, c = svc
    assert c.post("/report", json=BODY).status_code == 401
    assert c.post("/report", json=BODY, headers={"x-internal-token": "wrong"}).status_code == 401


def test_report_ok(svc, monkeypatch):
    main, c = svc
    monkeypatch.setattr(main.rag, "run_pipeline",
                        lambda m, i: {"report": "hi", "reference_report": {"compared": {}}, "findings": ["x"]})
    r = c.post("/report", json=BODY, headers={"x-internal-token": "secret"})
    assert r.status_code == 200 and r.json()["report"] == "hi"


def test_missing_profile(svc):
    main, c = svc
    r = c.post("/report", json={**BODY, "intake": {}}, headers={"x-internal-token": "secret"})
    assert r.status_code == 422


def test_bedrock_throttle_is_retryable(svc, monkeypatch):
    main, c = svc
    req = httpx.Request("POST", "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages")

    def throttled(m, i):
        raise anthropic.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)

    monkeypatch.setattr(main.rag, "run_pipeline", throttled)
    assert c.post("/report", json=BODY, headers={"x-internal-token": "secret"}).status_code == 429


def test_models_default_to_bedrock_ids(svc):
    main, c = svc
    h = c.get("/health").json()
    assert h["query_model"].startswith("anthropic.") and h["report_model"].startswith("anthropic.")
