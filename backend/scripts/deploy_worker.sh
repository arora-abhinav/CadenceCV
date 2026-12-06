#!/bin/bash
# Build the GPU worker image (linux/amd64, weights baked in), push it to ECR, and restart the container on the EC2
# box through SSM Run Command (no SSH). Needs: docker buildx running, aws cli logged in, `terraform apply` done.
#   ./backend/scripts/deploy_worker.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
TF="terraform -chdir=backend/infra/terraform"
REGION=${AWS_REGION:-us-east-1}
REPO=$($TF output -raw ecr_repository_url)
INSTANCE=$($TF output -raw worker_instance_id)
TAG=$(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)

for f in ml/weights/rtmpose ml/weights/footnet_lstm_best_rtmpose.pth ml/weights/scaler_means_and_dev_rtmpose.pkl; do
  [ -e "$f" ] || { echo "missing $f (weights are gitignored, copy them in first)"; exit 1; }
done

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${REPO%%/*}"
docker buildx build --platform linux/amd64 -f backend/worker/Dockerfile -t "$REPO:$TAG" -t "$REPO:latest" --push .

if [ -z "$INSTANCE" ] || [ "$INSTANCE" = "null" ]; then
  echo "pushed $REPO:$TAG, no worker instance running (worker_enabled = false?)"; exit 0
fi
CMD_ID=$(aws ssm send-command --region "$REGION" --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
  --comment "deploy stridelens worker $TAG" --parameters 'commands=["/usr/local/bin/stridelens-worker-run"]' \
  --query Command.CommandId --output text)
echo "restarting worker on $INSTANCE (ssm command $CMD_ID)..."
aws ssm wait command-executed --region "$REGION" --command-id "$CMD_ID" --instance-id "$INSTANCE" || true
aws ssm get-command-invocation --region "$REGION" --command-id "$CMD_ID" --instance-id "$INSTANCE" \
  --query '{status:Status,out:StandardOutputContent,err:StandardErrorContent}' --output yaml
