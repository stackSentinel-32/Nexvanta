# Stage 1: Build React frontend
FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Minimal Python runtime serving API + built SPA
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    GENAI_ENABLED=false \
    STOCKRESCUE_PUBLIC_DEMO=true

WORKDIR /app

COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY src/ ./src/
COPY dataset/synthetic/dark_store_1s_2d_seed42.sqlite ./dataset/synthetic/dark_store_1s_2d_seed42.sqlite
COPY artifacts/evaluation/quick/summary.json ./artifacts/evaluation/quick/summary.json
COPY artifacts/evaluation/comprehensive/summary.json ./artifacts/evaluation/comprehensive/summary.json
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/artifacts/demo \
    && chown -R appuser:appuser /app/artifacts /app/dataset

USER appuser
EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
