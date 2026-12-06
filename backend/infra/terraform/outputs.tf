output "s3_bucket" {
  value = aws_s3_bucket.videos.bucket
}

output "sqs_queue_url" {
  value = aws_sqs_queue.jobs.url
}

output "sqs_dlq_url" {
  value = aws_sqs_queue.jobs_dlq.url
}

output "ecr_repository_url" {
  value = aws_ecr_repository.worker.repository_url
}

output "worker_instance_id" {
  value = try(aws_instance.worker[0].id, null)
}

output "worker_env_parameter" {
  value = "/${var.project}/worker/env"
}

output "api_iam_user" {
  value = aws_iam_user.api.name
}

output "rag_iam_user" {
  value = aws_iam_user.rag.name
}
