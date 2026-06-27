FROM python:3.11-slim
WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir .

# Warm Chroma's local embedding model at build time -- it's a ~79MB
# ONNX download on first use, the same kind of slow-first-request
# problem Trivy's vulnerability DB was for the sibling IntelliPatch
# project's container.
RUN python -c "import chromadb; c = chromadb.Client(); col = c.create_collection('warmup'); col.add(documents=['warmup'], ids=['1'])"

# Overridden per-service in docker-compose.yml.
CMD ["uvicorn", "reelemin.services.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
