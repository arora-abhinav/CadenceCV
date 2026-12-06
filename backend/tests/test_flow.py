#End to end over the whole backend with aws mocked (moto) and sqlite standing in for postgres:
#api create -> upload -> submit -> sqs -> worker -> rag -> GET report. The ml pipeline and the rag service are
#stubbed (they have their own checks), everything else is the real code. No credentials or network needed.
#   source .cadence_cv/bin/activate && pytest backend/tests -q
import json

import boto3
import cv2
import numpy as np
import pytest
from moto import mock_aws

INTAKE_BODY = {
    "filename": "my run.mp4", "content_type": "video/mp4", "size_bytes": 1234, "shin_length_m": 0.4,
    "profile": {"sex": "male", "age": 25, "height_m": 1.78, "mass_kg": 70, "speed_kmh": 10},
    "pain": {"location": "knee_anterior", "side": "left", "duration": "3 weeks", "aggravated_by": "downhill"},
    "weekly_km_change_pct": 45,
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'jobs.db'}")
    monkeypatch.setenv("S3_BUCKET", "stridelens-test")
    monkeypatch.setenv("RAG_SERVICE_URL", "http://rag.invalid")
    monkeypatch.setenv("INTERNAL_TOKEN", "secret")
    monkeypatch.setenv("MAX_ATTEMPTS", "2")
    with mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="stridelens-test")
        q = boto3.client("sqs", region_name="us-east-1").create_queue(
            QueueName="jobs.fifo", Attributes={"FifoQueue": "true"})
        monkeypatch.setenv("SQS_QUEUE_URL", q["QueueUrl"])

        from backend.common import aws, config, db
        for f in (config.get_settings, db.get_engine, aws.s3, aws.sqs):
            f.cache_clear()
        db.init_db()
        yield
        for f in (config.get_settings, db.get_engine, aws.s3, aws.sqs):
            f.cache_clear()


@pytest.fixture
def client(env):
    from fastapi.testclient import TestClient
    from backend.api.main import app
    with TestClient(app) as c:
        yield c


def _tiny_video(path, seconds=2, fps=30):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 64))
    for i in range(seconds * fps):
        w.write(np.full((64, 64, 3), i % 255, np.uint8))
    w.release()
    return path.read_bytes()


def _upload_and_submit(client, tmp_path):
    from backend.common import aws, config
    r = client.post("/jobs", json=INTAKE_BODY)
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["upload_url"].startswith("https://")
    #nothing uploaded yet -> submit refuses
    assert client.post(f"/jobs/{job['job_id']}/submit").status_code == 409

    #the browser's PUT, done straight against the (mocked) bucket
    key = f"uploads/{job['job_id']}.mp4"
    aws.s3().put_object(Bucket=config.get_settings().s3_bucket, Key=key, Body=_tiny_video(tmp_path / "v.mp4"))
    r = client.post(f"/jobs/{job['job_id']}/submit")
    assert r.status_code == 202 and r.json()["status"] == "queued"
    #double submit is harmless and doesnt queue it twice
    assert client.post(f"/jobs/{job['job_id']}/submit").json()["status"] == "queued"
    return job["job_id"]


def _receive():
    from backend.common import aws, config
    resp = aws.sqs().receive_message(QueueUrl=config.get_settings().sqs_queue_url, MaxNumberOfMessages=10,
                                     WaitTimeSeconds=0)
    return resp.get("Messages", [])


def test_happy_path(client, tmp_path):
    from backend.worker import worker
    job_id = _upload_and_submit(client, tmp_path)
    msgs = _receive()
    assert len(msgs) == 1 and json.loads(msgs[0]["Body"]) == {"job_id": job_id}

    seen = {}

    def fake_analyse(path, intake):
        seen["path"] = path
        seen["intake"] = intake
        return {"Cadence": 2.8, "Warnings": []}

    def fake_rag(jid, metrics, intake):
        return {"report": "# your report", "reference_report": {"compared": {}}, "findings": []}

    worker.handle_message(msgs[0], analyse=fake_analyse, call_rag=fake_rag)
    assert seen["intake"]["profile"]["speed_kmh"] == 10 and seen["intake"]["shin_length_m"] == 0.4
    assert _receive() == []   #acked

    body = client.get(f"/jobs/{job_id}").json()
    assert body["status"] == "done"
    assert body["report"] == "# your report"
    assert body["metrics"] == {"Cadence": 2.8, "Warnings": []}
    assert abs(body["duration_s"] - 2.0) < 0.1

    #a redelivered message for a finished job is just acked, nothing reruns
    assert worker.process_job(job_id, analyse=lambda *a: pytest.fail("reran"),
                              call_rag=lambda *a: pytest.fail("reran")) is True


def test_rag_outage_retries_without_rerunning_gpu(client, tmp_path):
    from backend.worker import worker
    job_id = _upload_and_submit(client, tmp_path)
    calls = {"analyse": 0}

    def analyse(path, intake):
        calls["analyse"] += 1
        return {"Cadence": 2.8}

    def rag_down(*a):
        raise worker.TransientError("rag service returned 503")

    assert worker.process_job(job_id, analyse=analyse, call_rag=rag_down) is False
    assert client.get(f"/jobs/{job_id}").json()["status"] == "generating_report"

    ok = lambda *a: {"report": "r", "reference_report": {}, "findings": []}  # noqa: E731
    assert worker.process_job(job_id, analyse=analyse, call_rag=ok) is True
    assert calls["analyse"] == 1      #the retry went straight to the report
    assert client.get(f"/jobs/{job_id}").json()["status"] == "done"


def test_gives_up_after_max_attempts(client, tmp_path):
    from backend.worker import worker
    job_id = _upload_and_submit(client, tmp_path)

    def rag_down(*a):
        raise worker.TransientError("down")

    analyse = lambda *a: {"Cadence": 2.8}  # noqa: E731
    assert worker.process_job(job_id, analyse=analyse, call_rag=rag_down) is False
    assert worker.process_job(job_id, analyse=analyse, call_rag=rag_down) is True
    body = client.get(f"/jobs/{job_id}").json()
    assert body["status"] == "failed" and "gave up after 2" in body["error"]


def test_pipeline_error_fails_immediately(client, tmp_path):
    from backend.worker import worker
    job_id = _upload_and_submit(client, tmp_path)

    def boom(path, intake):
        raise ValueError("fewer than 2 strikes")

    assert worker.process_job(job_id, analyse=boom, call_rag=lambda *a: pytest.fail("no")) is True
    body = client.get(f"/jobs/{job_id}").json()
    assert body["status"] == "failed" and "fewer than 2 strikes" in body["error"]


def test_too_long_video_rejected(client, tmp_path, monkeypatch):
    from backend.common import config
    from backend.worker import worker
    monkeypatch.setenv("MAX_VIDEO_SECONDS", "1")
    config.get_settings.cache_clear()
    job_id = _upload_and_submit(client, tmp_path)
    assert worker.process_job(job_id, analyse=lambda *a: pytest.fail("no"), call_rag=lambda *a: pytest.fail("no"))
    assert "limit is 1s" in client.get(f"/jobs/{job_id}").json()["error"]


def test_validation_and_unknown_job(client):
    bad = {**INTAKE_BODY, "content_type": "application/x-sh"}
    assert client.post("/jobs", json=bad).status_code == 422
    huge = {**INTAKE_BODY, "size_bytes": 10 ** 12}
    assert client.post("/jobs", json=huge).status_code == 413
    assert client.get("/jobs/nope").status_code == 404


def test_purge_expired(client, tmp_path):
    from datetime import timedelta
    from backend.common import db
    from backend.worker import worker
    job_id = _upload_and_submit(client, tmp_path)
    worker.process_job(job_id, analyse=lambda *a: {"x": 1},
                       call_rag=lambda *a: {"report": "r", "reference_report": {}, "findings": []})
    db.set_fields(db.get_engine(), job_id, finished_at=db.now() - timedelta(hours=48))
    assert db.purge_expired(db.get_engine(), 24) == 1
    body = client.get(f"/jobs/{job_id}").json()
    assert body["status"] == "expired" and body["report"] is None
