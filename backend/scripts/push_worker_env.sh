#!/bin/bash
# Push backend/.env.worker (gitignored) into SSM Parameter Store as a SecureString. The EC2 worker reads it on every
# (re)start, so the .env file on your machine stays the one source of truth and the secrets never sit in user data.
#   ./backend/scripts/push_worker_env.sh            then   ./backend/scripts/deploy_worker.sh   to restart with it
set -euo pipefail
cd "$(dirname "$0")/../.."
ENV_FILE=backend/.env.worker
PARAM=${WORKER_ENV_PARAM:-/stridelens/worker/env}
REGION=${AWS_REGION:-us-east-1}

[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE (copy backend/.env.worker.example)"; exit 1; }
# strip comments/blank lines, docker --env-file wants plain KEY=VALUE
CONTENT=$(grep -v -E '^\s*(#|$)' "$ENV_FILE")
aws ssm put-parameter --region "$REGION" --name "$PARAM" --type SecureString --overwrite --value "$CONTENT" >/dev/null
echo "pushed $(echo "$CONTENT" | wc -l | tr -d ' ') vars to $PARAM"
