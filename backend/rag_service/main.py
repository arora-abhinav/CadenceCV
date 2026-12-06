#The "cpu inference" box: the rag pipeline behind one http endpoint, run on railway in docker. The gpu worker POSTs
#the metrics it calculated + the runners intake, this runs reference comparison -> haiku queries -> dense+bm25
#retrieval -> sonnet report (both models on bedrock) and sends the report back in the response body.
#Stateless on purpose, the worker is the one that writes the result to the jobs table, so if this box restarts
#mid report the worker just retries it
import hmac
import logging
import sys
from pathlib import Path

import anthropic
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
#sample_rag_system does `from reference_values import ...`, so ml/rag has to be importable as a top level dir
sys.path.insert(0, str(ROOT / "ml" / "rag"))
from backend.common.config import get_settings  # noqa: E402

log = logging.getLogger("stridelens.rag")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

#importing this loads the sentence transformer + makes the db engine + the bedrock client, once per process
import sample_rag_system as rag  # noqa: E402

app = FastAPI(title="StrideLens RAG", version="1.0")


class ReportRequest(BaseModel):
    job_id: str
    metrics: dict
    intake: dict


class ReportResponse(BaseModel):
    job_id: str
    report: str
    reference_report: dict
    findings: list[str]


def _check_token(token):
    expected = get_settings().internal_token
    #refuse everything if the token was never configured, an empty secret would let anyone through
    if not expected or not token or not hmac.compare_digest(token, expected):
        raise HTTPException(401, "bad internal token")


@app.get("/health")
def health():
    return {"ok": True, "query_model": rag.QUERY_MODEL, "report_model": rag.REPORT_MODEL}


#plain def (not async) so fastapi runs it in its threadpool, the pipeline is all blocking calls
@app.post("/report", response_model=ReportResponse)
def report(body: ReportRequest, x_internal_token: str | None = Header(default=None)):
    _check_token(x_internal_token)
    if "profile" not in body.intake:
        raise HTTPException(422, "intake.profile is required for the reference comparison")
    log.info("report for job %s", body.job_id)
    try:
        out = rag.run_pipeline(body.metrics, body.intake)
    except anthropic.RateLimitError:
        #429 tells the worker to back off and retry rather than fail the job
        log.warning("bedrock throttled job %s", body.job_id)
        raise HTTPException(429, "bedrock is throttling, retry later")
    except anthropic.APIStatusError as e:
        log.error("bedrock error for job %s: %s %s", body.job_id, e.status_code, e.message)
        raise HTTPException(502, f"bedrock returned {e.status_code}")
    except anthropic.APIConnectionError:
        log.exception("couldnt reach bedrock for job %s", body.job_id)
        raise HTTPException(503, "couldnt reach bedrock")
    return ReportResponse(job_id=body.job_id, **out)
