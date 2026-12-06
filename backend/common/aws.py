#boto3 clients for the two aws pieces the backend touches: s3 (the videos) and sqs (the job queue). Credentials are
#never passed in here, boto3 finds them itself: AWS_ACCESS_KEY_ID/SECRET from the .env on railway, the instance role
#on the ec2 worker. AWS_ENDPOINT_URL is only for pointing at moto/localstack when testing
import json
from functools import lru_cache

import boto3
from botocore.config import Config

from .config import get_settings


def _client(service):
    s = get_settings()
    #sigv4 + the regional endpoint, otherwise presigned urls for a fresh bucket outside us-east-1 can 307 redirect,
    #which breaks the browsers PUT
    cfg = Config(region_name=s.aws_region, signature_version="s3v4", s3={"addressing_style": "virtual"},
                 retries={"max_attempts": 5, "mode": "standard"})
    return boto3.client(service, endpoint_url=s.aws_endpoint_url, config=cfg)


@lru_cache
def s3():
    return _client("s3")


@lru_cache
def sqs():
    return _client("sqs")


def presign_upload(key, content_type, ttl_s):
    s = get_settings()
    return s3().generate_presigned_url(
        "put_object",
        Params={"Bucket": s.s3_bucket, "Key": key, "ContentType": content_type},
        ExpiresIn=ttl_s,
    )


def head_upload(key):
    #None if the browser never actually uploaded it
    s = get_settings()
    try:
        return s3().head_object(Bucket=s.s3_bucket, Key=key)
    except s3().exceptions.ClientError as e:
        if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
            return None
        raise


def download(key, path):
    s = get_settings()
    s3().download_file(s.s3_bucket, key, str(path))


def enqueue_job(job_id):
    #FIFO queue. group id = job id so one slow video never blocks the ones behind it once theres more than one
    #worker, and dedup id = job id so a double clicked submit inside sqs's 5 min window only queues it once.
    #(prioritising short videos is a later thing, the diagram says so too)
    s = get_settings()
    return sqs().send_message(
        QueueUrl=s.sqs_queue_url,
        MessageBody=json.dumps({"job_id": job_id}),
        MessageGroupId=job_id,
        MessageDeduplicationId=job_id,
    )
