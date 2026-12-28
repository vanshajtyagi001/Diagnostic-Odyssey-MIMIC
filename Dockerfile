FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/usr/local/share/nltk_data

WORKDIR /app

# Install lean runtime dependencies only (keeps image small vs. full ML stack)
COPY backend/requirements-api.txt /app/backend/requirements-api.txt
RUN pip install --no-cache-dir -r /app/backend/requirements-api.txt \
    && python -m nltk.downloader -d /usr/local/share/nltk_data punkt punkt_tab

# Copy only the API code
COPY backend/cache.py /app/backend/cache.py
COPY backend/security.py /app/backend/security.py
COPY backend/main.py /app/backend/main.py

# Run as a non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app /usr/local/share/nltk_data
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Render supplies PORT; local Docker falls back to 8000.
CMD ["sh", "-c", "exec uvicorn main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8000}"]
