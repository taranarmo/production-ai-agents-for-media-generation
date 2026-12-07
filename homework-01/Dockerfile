# Homework 1: Lean Sana batch worker image for Nebius Serverless AI Jobs.
# Build from the homework-01 folder:
#   cd homework-01
#   docker buildx build --platform linux/amd64 -t sana-calendar-worker:v0.1.0 .
FROM pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1 HF_HOME=/cache/huggingface

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

RUN mkdir -p /cache /data

COPY generate_calendar.py months.csv /app/

ENTRYPOINT ["python", "/app/generate_calendar.py"]
CMD ["--months", "/app/months.csv", "--n", "12", "--out", "/data/runs/hw1-calendar"]
