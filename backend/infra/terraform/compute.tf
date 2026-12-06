# ---------- EC2 GPU worker (replaces the ASUS GX10) ----------
data "aws_ssm_parameter" "worker_ami" {
  name = var.worker_ami_ssm_parameter
}

data "aws_vpc" "default" {
  default = true
}

# no inbound at all: the worker only makes outbound calls (SQS, S3, ECR, Postgres, the RAG service)
resource "aws_security_group" "worker" {
  name        = "${var.project}-worker"
  description = "GPU worker, egress only"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "worker" {
  count                  = var.worker_enabled ? 1 : 0
  ami                    = data.aws_ssm_parameter.worker_ami.value
  instance_type          = var.worker_instance_type
  iam_instance_profile   = aws_iam_instance_profile.worker.name
  vpc_security_group_ids = [aws_security_group.worker.id]

  # IMDSv2 only. hop limit 2 so the docker container can still reach the instance role credentials
  metadata_options {
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  root_block_device {
    volume_size = var.worker_root_volume_gb
    volume_type = "gp3"
    encrypted   = true
  }

  user_data = templatefile("${path.module}/worker_user_data.sh.tftpl", {
    region     = var.region
    image      = "${aws_ecr_repository.worker.repository_url}:latest"
    registry   = split("/", aws_ecr_repository.worker.repository_url)[0]
    env_param  = "/${var.project}/worker/env"
  })
  user_data_replace_on_change = true

  # the AMI parameter moves every few weeks, dont recreate the box just because a newer AMI exists
  lifecycle {
    ignore_changes = [ami]
  }

  tags = { Name = "${var.project}-worker" }
}
