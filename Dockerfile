FROM python:3.12-slim

# Prevent Python from creating .pyc files and ensure logs are displayed immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# dependencies first: this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ .

# uploads and the local Qdrant data live in assets/, logs in logs/: mount them as volumes
RUN useradd --create-home app \
    && mkdir -p assets/files assets/database logs \
    && chown -R app:app /app
USER app

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
