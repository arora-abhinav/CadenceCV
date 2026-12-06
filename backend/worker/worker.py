#The "gpu inference" box, on an EC2 gpu instance instead of the GX10. Long polls the sqs fifo queue, pulls the video
#from s3, runs analyse_video (rtmpose on cuda -> lstm events -> metrics), POSTs the metrics + intake to the rag
#service, and writes the metrics + report onto the job row.
#
#sqs is at-least-once, so everything here assumes a message can show up twice or come back after a crash:
#  - a job is only claimed through a guarded status update (db.transition), a finished job just gets acked
#  - a heartbeat thread keeps extending the messages visibility while a long video is processing
#  - if the gpu half already finished on an earlier attempt, a retry goes straight to the report
#  - MAX_ATTEMPTS bad tries -> failed, and the queues redrive policy sends it to the dlq as a backstop
import json
import logging
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.common import aws, db  # noqa: E402
from backend.common.config import get_settings  # noqa: E402

log = logging.getLogger("stridelens.worker")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

#how far each heartbeat pushes the message out, and how often it beats. beat < extension so it never lapses
VISIBILITY_EXTENSION_S = 600
HEARTBEAT_EVERY_S = 120
#a transient failure (rag down, bedrock throttling) comes back after this instead of the full visibility timeout
RETRY_DELAY_S = 60
PURGE_EVERY_S = 600
RAG_TIMEOUT_S = 300


class PermanentError(Exception):
    #bad input (unreadable video, too long, no runner found) - retrying wont help, fail the job straight away
    pass


class TransientError(Exception):
    #infra hiccup - leave the message on the queue and try again
    pass


def _analyse(video_path, intake):
    #imported here, not at the top: it pulls in torch/onnxruntime and loads rtmpose, which the tests dont want.
    #inference_metrics does `from footnet_inference import ...`, so ml/src/inference has to be on the path too
    for p in (ROOT / "ml" / "src", ROOT / "ml" / "src" / "inference"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from inference_metrics import analyse_video
    from utils.numpy_encoder import NumpyEncoder

    p = intake["profile"]
    res = analyse_video(str(video_path), intake["shin_length_m"], p["height_m"], mass_kg=p["mass_kg"],
                        speed_kmh=p["speed_kmh"])
    #round trip through the pipelines own encoder so numpy types become plain json before they hit postgres/http
    return json.loads(json.dumps(res, cls=NumpyEncoder))


def _call_rag(job_id, metrics, intake):
    s = get_settings()
    try:
        r = httpx.post(f"{s.rag_service_url}/report", timeout=RAG_TIMEOUT_S,
                       headers={"x-internal-token": s.internal_token},
                       json={"job_id": job_id, "metrics": metrics, "intake": intake})
    except httpx.HTTPError as e:
        raise TransientError(f"rag service unreachable: {e}") from e
    if r.status_code == 429 or r.status_code >= 500:
        raise TransientError(f"rag service returned {r.status_code}")
    if r.status_code != 200:
        #401/422 = my config or my payload is wrong, retrying the same thing wont fix it
        raise PermanentError(f"rag service rejected the job ({r.status_code}): {r.text[:300]}")
    return r.json()


def _probe(video_path):
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise PermanentError("couldnt open the video file")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    finally:
        cap.release()
    if fps <= 0 or frames <= 0:
        raise PermanentError("video has no readable frames")
    return fps, frames / fps


def _cleanup_caches(job_id):
    #the pipeline caches the normalised keypoints per video NAME in ml/weights. the video is saved as <job_id>.mp4,
    #so the cache is per job and would just pile up on the box forever
    for f in (ROOT / "ml" / "weights").glob(f"normalised_keypoints_*_{job_id}.pkl"):
        f.unlink(missing_ok=True)


class Heartbeat:
    #keeps pushing the sqs message's visibility out while a job runs, so a slow video isnt handed to another worker
    def __init__(self, receipt_handle):
        self.receipt_handle = receipt_handle
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        s = get_settings()
        while not self._stop.wait(HEARTBEAT_EVERY_S):
            try:
                aws.sqs().change_message_visibility(QueueUrl=s.sqs_queue_url, ReceiptHandle=self.receipt_handle,
                                                    VisibilityTimeout=VISIBILITY_EXTENSION_S)
            except Exception:
                log.exception("heartbeat failed")

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)


def process_job(job_id, analyse=_analyse, call_rag=_call_rag):
    #returns True when the message can be deleted (done, failed for good, or nothing to do), False to retry it
    s = get_settings()
    engine = db.get_engine()
    job = db.get_job(engine, job_id)
    if job is None:
        log.warning("message for unknown job %s, dropping it", job_id)
        return True
    if job["status"] in (db.DONE, db.FAILED, db.EXPIRED):
        log.info("job %s is already %s, acking the duplicate", job_id, job["status"])
        return True

    attempts = (job["attempts"] or 0) + 1
    resume_at_report = job["status"] == db.GENERATING_REPORT and job["metrics"] is not None
    claim_to = db.GENERATING_REPORT if resume_at_report else db.PROCESSING
    if not db.transition(engine, job_id, [db.QUEUED, db.PROCESSING, db.GENERATING_REPORT], claim_to,
                         attempts=attempts, started_at=job["started_at"] or db.now(), error=None):
        log.info("job %s moved on under me, skipping", job_id)
        return True

    try:
        metrics = job["metrics"]
        if not resume_at_report:
            with tempfile.TemporaryDirectory() as tmp:
                video_path = Path(tmp) / f"{job_id}{Path(job['s3_key']).suffix or '.mp4'}"
                try:
                    aws.download(job["s3_key"], video_path)
                except Exception as e:
                    raise TransientError(f"s3 download failed: {e}") from e
                fps, duration = _probe(video_path)
                db.set_fields(engine, job_id, fps=fps, duration_s=duration)
                if duration > s.max_video_seconds:
                    raise PermanentError(f"video is {duration:.0f}s long, the limit is {s.max_video_seconds:.0f}s")
                t0 = time.time()
                try:
                    metrics = analyse(video_path, job["intake"])
                except (PermanentError, TransientError):
                    raise
                except Exception as e:
                    #the pipeline raising on a readable video is almost always the video (nobody in frame, too few
                    #strikes), not the box, so dont burn more gpu attempts on it
                    raise PermanentError(f"analysis failed: {type(e).__name__}: {e}") from e
                finally:
                    _cleanup_caches(job_id)
                log.info("job %s analysed in %.1fs (%.1fs of video)", job_id, time.time() - t0, duration)
            db.transition(engine, job_id, [db.PROCESSING], db.GENERATING_REPORT, metrics=metrics)

        out = call_rag(job_id, metrics, job["intake"])
        db.transition(engine, job_id, [db.GENERATING_REPORT], db.DONE, report=out["report"],
                      reference_report=out.get("reference_report"), finished_at=db.now())
        log.info("job %s done", job_id)
        return True

    except PermanentError as e:
        log.warning("job %s failed: %s", job_id, e)
        db.set_fields(engine, job_id, status=db.FAILED, error=str(e), finished_at=db.now())
        return True
    except Exception as e:
        #transient (or something i didnt see coming): retry until the attempts run out
        log.exception("job %s attempt %d hit an error", job_id, attempts)
        if attempts >= s.max_attempts:
            db.set_fields(engine, job_id, status=db.FAILED, finished_at=db.now(),
                          error=f"gave up after {attempts} attempts: {e}")
            return True
        db.set_fields(engine, job_id, error=f"attempt {attempts} failed, retrying: {e}")
        return False


def handle_message(msg, **kwargs):
    s = get_settings()
    try:
        job_id = json.loads(msg["Body"])["job_id"]
    except (ValueError, KeyError, TypeError):
        log.error("unparseable message, dropping it: %r", msg.get("Body", "")[:200])
        aws.sqs().delete_message(QueueUrl=s.sqs_queue_url, ReceiptHandle=msg["ReceiptHandle"])
        return
    with Heartbeat(msg["ReceiptHandle"]):
        finished = process_job(job_id, **kwargs)
    if finished:
        aws.sqs().delete_message(QueueUrl=s.sqs_queue_url, ReceiptHandle=msg["ReceiptHandle"])
    else:
        aws.sqs().change_message_visibility(QueueUrl=s.sqs_queue_url, ReceiptHandle=msg["ReceiptHandle"],
                                            VisibilityTimeout=RETRY_DELAY_S)


def warm_up():
    #load rtmpose (+ cuda session init, the slow part) before taking the first job, so job 1 isnt 30s slower
    for p in (ROOT / "ml" / "src", ROOT / "ml" / "src" / "inference"):
        sys.path.insert(0, str(p))
    from utils.pose_backend import load_rtmpose_models, pick_providers
    load_rtmpose_models()
    log.info("pose models loaded on %s", pick_providers()[0])


def main():
    s = get_settings()
    for name in ("database_url", "s3_bucket", "sqs_queue_url", "rag_service_url", "internal_token"):
        if not getattr(s, name):
            sys.exit(f"{name.upper()} is not set")
    db.init_db()
    if os.getenv("WORKER_SKIP_WARMUP") != "1":
        warm_up()

    #docker stop / systemd sends SIGTERM: finish the job in hand, then exit, so nothing gets cut off mid video
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    last_purge = 0.0
    log.info("worker polling %s", s.sqs_queue_url)
    while not stopping.is_set():
        if time.time() - last_purge > PURGE_EVERY_S:
            try:
                n = db.purge_expired(db.get_engine(), s.result_ttl_hours)
                if n:
                    log.info("expired %d old results", n)
            except Exception:
                log.exception("purge failed")
            last_purge = time.time()
        try:
            resp = aws.sqs().receive_message(QueueUrl=s.sqs_queue_url, MaxNumberOfMessages=1, WaitTimeSeconds=20,
                                             VisibilityTimeout=VISIBILITY_EXTENSION_S)
        except Exception:
            log.exception("receive failed, backing off")
            time.sleep(10)
            continue
        for msg in resp.get("Messages", []):
            handle_message(msg)
    log.info("worker stopped")


if __name__ == "__main__":
    main()
