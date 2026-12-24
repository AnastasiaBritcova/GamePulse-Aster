FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    GAMEPULSE_MODEL_VERSION=3

WORKDIR /app
COPY requirements-api.txt requirements.lock ./
RUN python -m pip install --no-cache-dir -r requirements-api.txt

COPY gamepulse/ ./gamepulse/
COPY serving/ ./serving/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=45s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).read()"]
CMD ["python", "-m", "uvicorn", "gamepulse.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
