# GPU-coordinator proxy — single-file aiohttp service.
# Slim Python base; deps are pinned in requirements.txt; image rebuilds only
# when those (or proxy.py) actually change.
FROM python:3.12-slim

WORKDIR /app

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY proxy.py .

# Both ports — the same process binds both via aiohttp AppRunner.
EXPOSE 1235 11435

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:1235/healthz',timeout=2).status==200 else 1)"

CMD ["python", "/app/proxy.py"]
