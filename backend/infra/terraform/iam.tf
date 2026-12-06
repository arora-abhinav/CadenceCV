# Least-privilege identities for the three services. No access keys are created here (they'd end up in the
# terraform state): create them for the two IAM users afterwards with
#   aws iam create-access-key --user-name stridelens-api
#   aws iam create-access-key --user-name stridelens-rag
# and put them in the Railway service variables / your local .env.

locals {
  uploads_arn = "${aws_s3_bucket.videos.arn}/uploads/*"
  worker_env_param_arn = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.me.account_id}:parameter/${var.project}/worker/*"
}

# ---------- API (Railway): presign uploads, check they landed, queue jobs ----------
resource "aws_iam_user" "api" {
  name = "${var.project}-api"
}

resource "aws_iam_user_policy" "api" {
  name = "api"
  user = aws_iam_user.api.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      # PutObject is what the presigned URL carries; GetObject is needed for the HeadObject check on submit
      { Effect = "Allow", Action = ["s3:PutObject", "s3:GetObject"], Resource = local.uploads_arn },
      { Effect = "Allow", Action = ["sqs:SendMessage"], Resource = aws_sqs_queue.jobs.arn },
    ]
  })
}

# ---------- RAG service (Railway): Bedrock only ----------
resource "aws_iam_user" "rag" {
  name = "${var.project}-rag"
}

resource "aws_iam_user_policy" "rag" {
  name = "bedrock"
  user = aws_iam_user.rag.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      # bedrock-mantle is the Messages API endpoint AnthropicBedrockMantle talks to. Narrow Resource to the two
      # model ARNs once you've confirmed them in the Bedrock console.
      { Effect = "Allow", Action = ["bedrock-mantle:CreateInference"], Resource = "*" },
    ]
  })
}

# ---------- GPU worker (EC2 instance role, no keys at all) ----------
resource "aws_iam_role" "worker" {
  name = "${var.project}-worker"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "ec2.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy" "worker" {
  name = "worker"
  role = aws_iam_role.worker.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["s3:GetObject"], Resource = local.uploads_arn },
      {
        Effect   = "Allow"
        Action   = ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:ChangeMessageVisibility", "sqs:GetQueueAttributes"]
        Resource = aws_sqs_queue.jobs.arn
      },
      # the worker's .env lives in SSM Parameter Store (scripts/push_worker_env.sh puts it there)
      { Effect = "Allow", Action = ["ssm:GetParameter"], Resource = local.worker_env_param_arn },
    ]
  })
}

# pull the worker image
resource "aws_iam_role_policy_attachment" "worker_ecr" {
  role       = aws_iam_role.worker.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

# SSM Session Manager + Run Command instead of SSH (no port 22, no key pair)
resource "aws_iam_role_policy_attachment" "worker_ssm" {
  role       = aws_iam_role.worker.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_instance_profile" "worker" {
  name = "${var.project}-worker"
  role = aws_iam_role.worker.name
}
