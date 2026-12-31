# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    HOME=/home/tts HF_HOME=/cache/huggingface XDG_CACHE_HOME=/cache \
    HF_HUB_DISABLE_TELEMETRY=1 NEUTTS_TELEMETRY=0 ORT_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libsndfile1 libgomp1 espeak-ng libespeak-ng1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 tts && useradd --uid 10001 --gid 10001 --create-home tts \
    && mkdir -p /cache/huggingface /app /jobs && chown -R 10001:10001 /cache /app /jobs
WORKDIR /app
COPY requirements-common.txt .
RUN pip install --disable-pip-version-check -r requirements-common.txt
COPY app/ /app/app/
USER 10001:10001
EXPOSE 8000
CMD ["python","-m","uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--workers","1","--limit-concurrency","256","--timeout-keep-alive","5","--timeout-graceful-shutdown","30","--no-access-log","--no-proxy-headers"]

FROM base AS neutts
USER root
RUN pip install --disable-pip-version-check --only-binary=:all: neutts==2.1.0
ENV TTS_BACKEND=neutts CUDA_VISIBLE_DEVICES=""
USER 10001:10001

FROM base AS kitten-base
USER root
COPY requirements-kitten.txt .
RUN pip install --disable-pip-version-check -r requirements-kitten.txt \
    && pip install --disable-pip-version-check --no-deps kittenml==0.9.9 \
    && pip install --disable-pip-version-check https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
ENV TTS_BACKEND=kitten

# Same code; only ONNX Runtime differs. The GPU package brings the CUDA 13 libraries (about 2.4 GB).
FROM kitten-base AS kitten-gpu
RUN pip install --disable-pip-version-check "onnxruntime-gpu[cuda,cudnn]==1.32.0"
ENV TTS_DEVICE=gpu
USER 10001:10001

FROM kitten-base AS kitten
RUN pip install --disable-pip-version-check onnxruntime==1.32.0
ENV CUDA_VISIBLE_DEVICES=""
USER 10001:10001
