#The "receptionist" from the system design: takes the runner's details, hands the browser a presigned s3 url to put
#the video in, queues the job, and hands back the report when its ready. No video bytes ever go through here (the
#browser PUTs straight to s3) and no ml runs here, so this can sit on a tiny railway box.
#
#flow the frontend follows:
#  1. POST /jobs                 intake + file info  -> job_id + presigned PUT url
#  2. PUT  <upload_url>          the video itself, straight to s3, with upload_headers
#  3. POST /jobs/{id}/submit     checks the upload landed, queues it on sqs
#  4. GET  /jobs/{id}            poll until status is done/failed, the report comes back in the same body
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

#so `uvicorn backend.api.main:app` works from the repo root and in the docker image alike
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.common import aws, db  # noqa: E402
from backend.common.config import get_settings  # noqa: E402
from backend.common.schemas import JobCreate, JobCreated, JobStatus  # noqa: E402

log = logging.getLogger("stridelens.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app):
    db.init_db()
    yield


app = FastAPI(title="StrideLens API", version="1.0", lifespan=lifespan)
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/jobs", response_model=JobCreated, status_code=201)
def create_job(body: JobCreate):
    s = get_settings()
    if body.size_bytes > s.max_upload_bytes:
        raise HTTPException(413, f"video is over the {s.max_upload_bytes // (1024 * 1024)} MB limit")
    job_id, key = db.create_job(
        db.get_engine(), s3_key_prefix=s.upload_prefix, filename=body.filename,
        content_type=body.content_type, size_bytes=body.size_bytes, intake=body.intake(),
    )
    url = aws.presign_upload(key, body.content_type, s.upload_url_ttl_s)
    log.info("created job %s", job_id)
    return JobCreated(job_id=job_id, upload_url=url, upload_headers={"Content-Type": body.content_type},
                      expires_in_s=s.upload_url_ttl_s)


@app.post("/jobs/{job_id}/submit", response_model=JobStatus, status_code=202)
def submit_job(job_id: str):
    s = get_settings()
    engine = db.get_engine()
    job = db.get_job(engine, job_id)
    if not job:
        raise HTTPException(404, "no such job")
    if job["status"] != db.AWAITING_UPLOAD:
        #submitting twice is harmless, just report where it is
        return _status(job)

    head = aws.head_upload(job["s3_key"])
    if head is None:
        raise HTTPException(409, "the video hasnt been uploaded yet")
    #the presigned url doesnt cap the size, so the real check is here before any gpu time gets spent on it
    if head["ContentLength"] > s.max_upload_bytes:
        raise HTTPException(413, "uploaded video is over the size limit")

    if not db.transition(engine, job_id, [db.AWAITING_UPLOAD], db.QUEUED,
                         submitted_at=db.now(), size_bytes=head["ContentLength"]):
        return _status(db.get_job(engine, job_id))
    try:
        aws.enqueue_job(job_id)
    except Exception:
        #put it back so the frontend can just retry the submit
        db.transition(engine, job_id, [db.QUEUED], db.AWAITING_UPLOAD, submitted_at=None)
        log.exception("enqueue failed for %s", job_id)
        raise HTTPException(503, "couldnt queue the job, try again")
    log.info("queued job %s", job_id)
    return _status(db.get_job(engine, job_id))


@app.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str):
    job = db.get_job(db.get_engine(), job_id)
    if not job:
        raise HTTPException(404, "no such job")
    return _status(job)


def _iso(dt):
    return dt.isoformat() if dt else None


def _status(job):
    done = job["status"] == db.DONE
    return JobStatus(
        job_id=job["job_id"],
        status=job["status"],
        created_at=_iso(job["created_at"]),
        finished_at=_iso(job["finished_at"]),
        duration_s=job["duration_s"],
        error=job["error"],
        #only a finished job carries results, no half written metrics while the report is still being made
        metrics=job["metrics"] if done else None,
        reference_report=job["reference_report"] if done else None,
        report=job["report"] if done else None,
    )
