# StrideLens backend (v1)

This implements `System Design whiteboard/Backend_Design.png`, with two swaps:

- An **EC2 GPU instance** (g6.xlarge, NVIDIA L4) replaces the ASUS GX10.
- **Amazon Bedrock** replaces the Claude API.

```
Next.js (Vercel)
   │  1 POST /jobs (intake)            ┌──────────────┐
   ├──────────────────────────────────►│ API (Railway)│──► Postgres: jobs row (awaiting_upload)
   │  ◄── job_id + presigned PUT url    └──────────────┘
   │  2 PUT video ─────────────────────────────────────► S3  uploads/<job_id>.mp4  (deleted after 90 days)
   │  3 POST /jobs/{id}/submit ───────► API ── HeadObject ok ──► SQS FIFO (+DLQ)   status: queued
   │                                                              │
   │                                         EC2 GPU worker ◄─────┘ long poll
   │                                         S3 download → analyse_video (RTMPose on CUDA → LSTM → metrics)
   │                                         status: processing → generating_report
   │                                              │ POST /report {metrics, intake}
   │                                              ▼
   │                                         RAG service (Railway, Docker) → Bedrock Haiku + Sonnet
   │                                              │ report in the response body
   │                                         worker writes metrics + report → status: done
   │  4 GET /jobs/{id}  (poll) ◄────────── API reads the jobs row
```

| Piece | Code | Runs on |
|---|---|---|
| API ("receptionist") | `api/main.py` | Railway (`api/Dockerfile`) |
| GPU worker | `worker/worker.py` | EC2 g6.xlarge (`worker/Dockerfile`, image in ECR) |
| RAG service | `rag_service/main.py` wraps `ml/rag/sample_rag_system.run_pipeline` | Railway (`rag_service/Dockerfile`) |
| Shared config, `jobs` table, S3/SQS | `common/` | all three |
| AWS infrastructure | `infra/terraform/` | S3, SQS FIFO + DLQ, ECR, IAM, EC2 |

### Design decisions

- **The API never handles video bytes.** The browser uploads straight to S3 with a presigned URL, so the API needs no large request bodies and can run on a tiny instance. Submitting checks the upload exists and is within the size limit before any GPU time is spent.
- **Duplicate deliveries are safe.** SQS can deliver a message more than once. A job only moves forward through guarded status updates, so a duplicate message just gets acknowledged. A heartbeat extends the message's visibility while a long video is processing. If the RAG call fails after the GPU stage finished, the retry goes straight to the report.
- **Failures are split into permanent and retryable.** Bad input (unreadable video, too long, the pipeline raising on the video) fails the job immediately. Infrastructure problems (S3, the RAG service, Bedrock throttling) retry up to `MAX_ATTEMPTS`; after that the job is marked failed. The DLQ catches anything that crashed the worker outright.
- **Results are not kept** (the v1 note on the diagram). The report has to live somewhere for the GET endpoint, so it sits on the job row and the worker blanks it after `RESULT_TTL_HOURS` (24 h by default).
- **The worker calls the RAG service synchronously.** This is simple and retryable, but the GPU sits idle for the 30–60 s the report takes. That's fine at v1 volume. Making the call asynchronous is the first optimisation if the queue backs up.
- **Bedrock** goes through `AnthropicBedrockMantle`, the Messages-API endpoint on Bedrock, so the request code didn't change. The models are the same ones as before, under Bedrock IDs: `anthropic.claude-haiku-4-5` for queries and `anthropic.claude-sonnet-5` for the report. You can override them with `BEDROCK_QUERY_MODEL` / `BEDROCK_REPORT_MODEL`.

## Run the tests (no credentials needed)

```bash
source .cadence_cv/bin/activate
pip install boto3 "moto[s3,sqs]" pytest
pytest backend/tests -q
```

`test_flow.py` runs the whole lifecycle (create → upload → submit → SQS → worker → GET), with AWS mocked by moto and SQLite in place of Postgres. Only the ML pipeline and the RAG service are stubbed. `test_rag_service.py` covers the RAG service's auth and its Bedrock error handling.

## Deploy, step by step

### 0. Prerequisites
- AWS CLI logged in as an admin for the account (`aws sts get-caller-identity`).
- Terraform ≥ 1.6, Docker with buildx running.
- **Bedrock model access** for Claude Haiku 4.5 and Claude Sonnet 5 in your region. Both are open access, but check the Bedrock console → Model access.
- **A GPU quota.** New accounts start with 0 vCPUs for "Running On-Demand G and VT instances". Request at least 4 (Service Quotas → EC2) before applying, or the instance won't launch.
- A Postgres with pgvector that Railway and EC2 can both reach. It holds the RAG `documents`/`chunks` tables and the new `jobs` table, which is created automatically on first start.

### 1. AWS infrastructure
```bash
cd backend/infra/terraform
cp terraform.tfvars.example terraform.tfvars      # set region + your Vercel origin
terraform init && terraform apply
terraform output
```
Then create access keys for the two Railway services. They aren't created in Terraform, so the secrets stay out of its state:
```bash
aws iam create-access-key --user-name stridelens-api
aws iam create-access-key --user-name stridelens-rag
```

### 2. RAG service on Railway
New service from this repo. In Settings, set the config file to `backend/rag_service/railway.json`. Variables:
`DATABASE_URL`, `AWS_REGION`, `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (the **rag** user's keys), `INTERNAL_TOKEN`.
Check it: `curl https://<rag>.up.railway.app/health`

### 3. API on Railway
Another service from the same repo, config file `backend/api/railway.json`. Variables:
`DATABASE_URL`, `AWS_REGION`, `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (the **api** user's keys), `S3_BUCKET`, `SQS_QUEUE_URL`, `CORS_ORIGINS`.

### 4. GPU worker on EC2
```bash
cp backend/.env.worker.example backend/.env.worker   # fill in DATABASE_URL, S3_BUCKET, SQS_QUEUE_URL, RAG_SERVICE_URL, INTERNAL_TOKEN
./backend/scripts/push_worker_env.sh                 # .env.worker -> SSM SecureString
./backend/scripts/deploy_worker.sh                   # build linux/amd64 image with weights, push to ECR, restart via SSM
```
The worker's logs: `aws ssm start-session --target <instance-id>`, then `docker logs -f stridelens-worker`.
The first log lines should say `pose models loaded on CUDAExecutionProvider`. If they say CPU, the GPU isn't being used.

### 5. Smoke test
```bash
API=https://<api>.up.railway.app
R=$(curl -s -X POST $API/jobs -H 'content-type: application/json' -d '{"filename":"v.mp4","content_type":"video/mp4",
  "size_bytes":'$(stat -f%z Videos/Video18.mp4)',"shin_length_m":0.4,
  "profile":{"sex":"male","age":25,"height_m":1.78,"mass_kg":70,"speed_kmh":10}}')
curl -X PUT -H 'Content-Type: video/mp4' --upload-file Videos/Video18.mp4 "$(echo $R | jq -r .upload_url)"
ID=$(echo $R | jq -r .job_id); curl -X POST $API/jobs/$ID/submit; sleep 60; curl $API/jobs/$ID | jq .status
```

## Running pieces locally against real AWS
```bash
cp backend/.env.example backend/.env    # fill it in
uvicorn backend.api.main:app --reload --port 8000
uvicorn backend.rag_service.main:app --port 8001
RAG_SERVICE_URL=http://localhost:8001 python -m backend.worker.worker   # CoreML on the Mac
```

## Cost notes
- A g6.xlarge left running is about $0.80/h (~$580/month). Use `worker_enabled = false` in tfvars, or stop the instance, when you're not processing. Scaling it to zero on queue depth (an ASG driven by `ApproximateNumberOfMessagesVisible`) is the natural next step.
- S3, SQS and ECR cost close to nothing at this volume. Bedrock is billed per token.

## Not in v1
No user accounts or auth on the API (job ids are random UUIDs, so they act as unguessable links), no rate limiting, and no priority by video duration (the FIFO group id is per job, so that can be added later).
