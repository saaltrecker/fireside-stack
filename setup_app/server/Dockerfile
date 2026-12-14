FROM python:3.11-slim
WORKDIR /opt/fireside
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --uid 10001 --create-home fireside
COPY gateway gateway
USER fireside
ENV PYTHONDONTWRITEBYTECODE=1 FS_DATA_DIR=/tmp/fireside
CMD ["python", "-m", "uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8100", "--no-access-log", "--no-proxy-headers", "--log-level", "warning"]
