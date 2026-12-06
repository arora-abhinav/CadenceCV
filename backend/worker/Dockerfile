# GPU worker image. Build from the REPO ROOT (it needs ml/src + the weights):
#   docker buildx build --platform linux/amd64 -f backend/worker/Dockerfile -t stridelens-worker .
# Run on the EC2 box with --gpus all (nvidia container toolkit comes with the Deep Learning AMI).
# The CUDA + cuDNN libs come in as pip wheels via onnxruntime-gpu[cuda,cudnn], so a slim python base is enough;
# only the NVIDIA driver comes from the host.
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/worker/requirements.txt /tmp/requirements.txt
RUN pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r /tmp/requirements.txt \
 && pip install --no-deps rtmlib==0.0.16

# weights are baked in, so an image tag pins the exact models it ran with
COPY ml/weights/rtmpose ml/weights/rtmpose
COPY ml/weights/footnet_lstm_best_rtmpose.pth ml/weights/scaler_means_and_dev_rtmpose.pkl ml/weights/
COPY ml/src ml/src
COPY backend backend

# the pipeline writes its per-video keypoint cache into ml/weights, so that dir has to be writable
RUN useradd --create-home --uid 1000 worker && chown -R worker /app/ml/weights
USER worker

CMD ["python", "-m", "backend.worker.worker"]
