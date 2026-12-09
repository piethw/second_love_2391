FROM python:3.13.16-slim


# Install uv (the package manager used in this project)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Install dependencies first, so Docker can cache this layer
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# Use the virtual environment created by uv
ENV PATH="/app/.venv/bin:$PATH"

# Copy the API code
COPY api ./api

# Copy the model file (models/ is not in git, it has to exist locally when building)
COPY models ./models

# Cloud Run sends requests to port 8080
CMD ["uvicorn", "api.fast:app", "--host", "0.0.0.0", "--port", "8080"]
