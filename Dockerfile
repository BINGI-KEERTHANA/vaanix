FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/render/project/.cache/huggingface \
    VAANIX_MAX_LOADED_ENGINES=1

# System dependency for English frontend (espeak-ng)
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

# Render provides PORT; app binds 0.0.0.0:$PORT
EXPOSE 7860

CMD ["python", "app.py"]
