# Reproducible runtime image for the RAG Eval Harness API.
FROM python:3.13-slim

# Don't write .pyc files and flush logs straight to stdout (better for containers).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Copy the project and install it (dependencies come from pyproject.toml).
COPY . .
RUN pip install .

EXPOSE 8000

# 0.0.0.0 so the server is reachable from outside the container.
CMD ["uvicorn", "rag_eval.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
