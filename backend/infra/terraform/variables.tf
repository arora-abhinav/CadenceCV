variable "region" {
  type    = string
  default = "us-east-1"
}

variable "project" {
  type    = string
  default = "stridelens"
}

# g6.xlarge = 1x NVIDIA L4 (24 GB), 4 vCPU, 16 GB RAM. Same class of GPU the GX10 note compared against.
variable "worker_instance_type" {
  type    = string
  default = "g6.xlarge"
}

# AWS Deep Learning Base AMI (NVIDIA driver + docker + nvidia container toolkit preinstalled), resolved via SSM
# so it is always the latest patch. Override if your region names it differently.
variable "worker_ami_ssm_parameter" {
  type    = string
  default = "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id"
}

variable "worker_root_volume_gb" {
  type    = number
  default = 100
}

# Set to false to tear the box down (or stop it from the console) when you're not processing anything, a g6.xlarge
# left running is ~$0.80/h.
variable "worker_enabled" {
  type    = bool
  default = true
}

# The Vercel origin(s) the browser uploads from. CORS on the bucket only allows PUTs from these.
variable "upload_cors_origins" {
  type    = list(string)
  default = ["http://localhost:3000"]
}

variable "upload_retention_days" {
  type    = number
  default = 90
}
