# ---------- S3: temporary video storage ----------
resource "aws_s3_bucket" "videos" {
  # account id in the name keeps it globally unique without a random suffix
  bucket = "${var.project}-videos-${data.aws_caller_identity.me.account_id}"
}

resource "aws_s3_bucket_public_access_block" "videos" {
  bucket                  = aws_s3_bucket.videos.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "videos" {
  bucket = aws_s3_bucket.videos.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "videos" {
  bucket = aws_s3_bucket.videos.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# The diagram's "delete files automatically if older than 90 days", scoped to the uploads prefix only
resource "aws_s3_bucket_lifecycle_configuration" "videos" {
  bucket = aws_s3_bucket.videos.id
  rule {
    id     = "expire-uploads"
    status = "Enabled"
    filter {
      prefix = "uploads/"
    }
    expiration {
      days = var.upload_retention_days
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

# Browser PUTs straight to S3 with the presigned URL, so the bucket has to allow that origin
resource "aws_s3_bucket_cors_configuration" "videos" {
  bucket = aws_s3_bucket.videos.id
  cors_rule {
    allowed_methods = ["PUT"]
    allowed_origins = var.upload_cors_origins
    allowed_headers = ["content-type"]
    max_age_seconds = 3000
  }
}

# ---------- SQS: FIFO job queue + dead letter queue ----------
resource "aws_sqs_queue" "jobs_dlq" {
  name                      = "${var.project}-jobs-dlq.fifo"
  fifo_queue                = true
  message_retention_seconds = 1209600 # 14 days, time to look at what broke
}

resource "aws_sqs_queue" "jobs" {
  name       = "${var.project}-jobs.fifo"
  fifo_queue = true
  # the worker sends an explicit dedup id (the job id), so no content-based dedup
  content_based_deduplication = false
  # the worker overrides this per receive and heartbeats it, this is just the floor
  visibility_timeout_seconds = 900
  message_retention_seconds  = 345600 # 4 days
  receive_wait_time_seconds  = 20
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.jobs_dlq.arn
    # above the app's own MAX_ATTEMPTS (3), so the app marks the job failed first and the DLQ only catches crashes
    maxReceiveCount = 5
  })
}

# ---------- ECR: worker image ----------
resource "aws_ecr_repository" "worker" {
  name                 = "${var.project}-worker"
  image_tag_mutability = "MUTABLE"
  force_delete         = true
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "worker" {
  repository = aws_ecr_repository.worker.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 10 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 10 }
      action       = { type = "expire" }
    }]
  })
}
