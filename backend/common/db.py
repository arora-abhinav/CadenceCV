#The "video metadata storage" box: one jobs table in the same postgres the rag chunks live in. SQLAlchemy core (no
#ORM), and plain JSON/String types so the tests can run the exact same code on sqlite.
#
#job lifecycle:
#  awaiting_upload -> queued -> processing -> generating_report -> done
#                                    \______________________________-> failed
#a job only moves forward through the guarded updates below, so a redelivered sqs message cant rerun a finished job
import uuid
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from sqlalchemy import (JSON, BigInteger, Column, DateTime, Float, Integer, MetaData, String, Table, Text,
                        create_engine, select, update)
from sqlalchemy.dialects.postgresql import JSONB

from .config import get_settings

AWAITING_UPLOAD = "awaiting_upload"
QUEUED = "queued"
PROCESSING = "processing"
GENERATING_REPORT = "generating_report"
DONE = "done"
FAILED = "failed"
EXPIRED = "expired"

_json = JSON().with_variant(JSONB(), "postgresql")
metadata = MetaData()

jobs = Table(
    "jobs", metadata,
    Column("job_id", String(36), primary_key=True),
    Column("status", String(32), nullable=False, index=True),
    Column("s3_key", Text, nullable=False),
    Column("filename", Text),
    Column("content_type", String(64)),
    Column("size_bytes", BigInteger),
    #filled in by the worker once it has opened the video
    Column("duration_s", Float),
    Column("fps", Float),
    Column("intake", _json),
    Column("metrics", _json),
    Column("reference_report", _json),
    Column("report", Text),
    Column("error", Text),
    Column("attempts", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("submitted_at", DateTime(timezone=True)),
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
)


def now():
    return datetime.now(timezone.utc)


@lru_cache
def get_engine(url=None):
    url = url or get_settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set (backend/.env or the repo root .env)")
    #pre_ping because railway/neon style postgres drops idle connections and the worker idles a lot
    return create_engine(url, pool_pre_ping=True, future=True)


def init_db(engine=None):
    #create-if-missing only. its one table, a migration tool isnt worth it until the schema actually changes
    metadata.create_all(engine or get_engine(), tables=[jobs])


def create_job(engine, *, s3_key_prefix, filename, content_type, size_bytes, intake):
    job_id = str(uuid.uuid4())
    #the key is built from the job id only, never the users file name (no path tricks, no PII in s3 keys)
    ext = ".mov" if content_type == "video/quicktime" else ".mp4"
    s3_key = f"{s3_key_prefix}{job_id}{ext}"
    with engine.begin() as conn:
        conn.execute(jobs.insert().values(
            job_id=job_id, status=AWAITING_UPLOAD, s3_key=s3_key, filename=filename, content_type=content_type,
            size_bytes=size_bytes, intake=intake, attempts=0, created_at=now(),
        ))
    return job_id, s3_key


def get_job(engine, job_id):
    with engine.connect() as conn:
        row = conn.execute(select(jobs).where(jobs.c.job_id == job_id)).mappings().first()
    return dict(row) if row else None


def transition(engine, job_id, from_statuses, to_status, **values):
    #moves a job only if its currently in one of from_statuses. returns True if this call did the move, which is
    #what makes the worker safe against sqs delivering the same message twice
    with engine.begin() as conn:
        res = conn.execute(
            update(jobs)
            .where(jobs.c.job_id == job_id, jobs.c.status.in_(list(from_statuses)))
            .values(status=to_status, **values)
        )
    return res.rowcount == 1


def set_fields(engine, job_id, **values):
    with engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.job_id == job_id).values(**values))


def purge_expired(engine, ttl_hours):
    #v1 has no accounts so results arent kept: once a finished job is older than the ttl its metrics/report/intake
    #get blanked and the row is marked expired (the row itself stays as a log of what was processed)
    cutoff = now() - timedelta(hours=ttl_hours)
    with engine.begin() as conn:
        res = conn.execute(
            update(jobs)
            .where(jobs.c.status.in_([DONE, FAILED]), jobs.c.finished_at < cutoff)
            .values(status=EXPIRED, metrics=None, reference_report=None, report=None, intake=None)
        )
    return res.rowcount
