FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY health_ai/requirements.txt ./health_ai_requirements.txt
RUN pip install --no-cache-dir -r health_ai_requirements.txt

COPY . .

# Pre-train model so the container is ready to serve
RUN python -m health_ai.ml_pipeline.train --n 700

EXPOSE 8000

ENV HOST=0.0.0.0
ENV PORT=8000

CMD ["uvicorn", "health_ai.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
