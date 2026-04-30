FROM python:3.11-slim

# Install system dependencies needed by Pillow / Torch
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN curl -sSL https://install.python-poetry.org | python3 - && \
    ln -s /root/.local/bin/poetry /usr/local/bin/poetry

# Disable virtualenv creation inside the container (install directly to system Python)
ENV POETRY_VIRTUALENVS_CREATE=false \
    POETRY_NO_INTERACTION=1

WORKDIR /service

# Copy only dependency files first to leverage Docker layer cache
COPY pyproject.toml poetry.lock ./

# Install production dependencies only
RUN poetry install --only main --no-root

# Copy application source
COPY app/ ./app/

# Persist the vector store on a named volume
VOLUME ["/service/chroma_db"]

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
