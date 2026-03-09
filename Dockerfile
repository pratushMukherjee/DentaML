FROM python:3.11-slim AS base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml README.md ./
COPY src/ src/
COPY data/ data/
COPY scripts/ scripts/
COPY models/ models/

# Install Python dependencies
RUN pip install --no-cache-dir -e .

# --- API stage ---
FROM base AS api
EXPOSE 8000
CMD ["uvicorn", "dentaml.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

# --- Dashboard stage ---
FROM base AS dashboard
EXPOSE 8501
COPY src/dentaml/frontend/.streamlit /app/.streamlit
CMD ["streamlit", "run", "src/dentaml/frontend/app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
