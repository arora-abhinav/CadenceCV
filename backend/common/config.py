#Every setting the backend services read, in one place. Values come off env vars, and locally off the gitignored
#.env files: backend/.env first, then the repo root .env (which already has DATABASE_URL). A real env var (railway,
#the docker --env-file on the ec2 box) always wins over a file, so the same code runs everywhere unchanged
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_env_files():
    #load_dotenv never overrides something already set, so the order here is priority order
    load_dotenv(REPO_ROOT / "backend" / ".env", override=False)
    load_dotenv(REPO_ROOT / ".env", override=False)


def _float(name, default):
    v = os.getenv(name)
    return float(v) if v not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    database_url: str
    aws_region: str
    s3_bucket: str
    sqs_queue_url: str
    #only set in local tests/dev to point boto3 at moto/localstack, never in prod
    aws_endpoint_url: str | None
    #prefix the raw uploads live under, the s3 lifecycle rule (90 days) is scoped to it
    upload_prefix: str
    #presigned PUT urls expire after this, the browser has to start the upload before then
    upload_url_ttl_s: int
    max_upload_bytes: int
    max_video_seconds: float
    #v1 doesnt keep reports (no accounts), so the worker blanks a finished job's metrics/report after this long
    result_ttl_hours: float
    rag_service_url: str
    #shared secret between the worker and the rag service, so only my worker can spend bedrock tokens
    internal_token: str
    #comma separated, the vercel domain(s)
    cors_origins: tuple[str, ...]
    max_attempts: int


@lru_cache
def get_settings() -> Settings:
    _load_env_files()
    return Settings(
        database_url=os.getenv("DATABASE_URL", ""),
        aws_region=os.getenv("AWS_REGION", "us-east-1"),
        s3_bucket=os.getenv("S3_BUCKET", ""),
        sqs_queue_url=os.getenv("SQS_QUEUE_URL", ""),
        aws_endpoint_url=os.getenv("AWS_ENDPOINT_URL") or None,
        upload_prefix=os.getenv("S3_UPLOAD_PREFIX", "uploads/"),
        upload_url_ttl_s=int(_float("UPLOAD_URL_TTL_S", 900)),
        max_upload_bytes=int(_float("MAX_UPLOAD_MB", 500) * 1024 * 1024),
        max_video_seconds=_float("MAX_VIDEO_SECONDS", 120),
        result_ttl_hours=_float("RESULT_TTL_HOURS", 24),
        rag_service_url=os.getenv("RAG_SERVICE_URL", "").rstrip("/"),
        internal_token=os.getenv("INTERNAL_TOKEN", ""),
        cors_origins=tuple(o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
                           if o.strip()),
        max_attempts=int(_float("MAX_ATTEMPTS", 3)),
    )
