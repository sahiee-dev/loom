FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY loom ./loom

RUN pip install --no-cache-dir .

EXPOSE 8420
CMD ["uvicorn", "loom.api:app", "--host", "0.0.0.0", "--port", "8420"]
