FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FM_LAB_ROOT=/app \
    PORT=8080

WORKDIR /app

# Install CPU-only PyTorch wheel first (~180MB) so pip install . reuses it instead of pulling CUDA wheels
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5"

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY artifacts ./artifacts
COPY web ./web

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
CMD ["sh", "-c", "fm-lab serve --host 0.0.0.0 --port ${PORT:-8080} --device cpu"]
