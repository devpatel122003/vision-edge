# CPU image for the scoring API (and the CLI). Model files are mounted, never baked in:
#   docker build -t visionedge .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/models:ro" visionedge serve --bundle /models/pixel.npz --host 0.0.0.0
# Backbone bundles also need the ResNet-18 weights mounted and passed with --weights.
# The same official image is mirrored at public.ecr.aws/docker/library/python:3.12-slim.
ARG BASE=python:3.12-slim
FROM ${BASE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TQDM_DISABLE=1 \
    PYTHONPATH=/app

WORKDIR /app
COPY requirements-lock.txt .
# Behind a TLS-intercepting proxy, pass its CA: docker build --secret id=ca,src=/path/ca.crt ...
RUN --mount=type=secret,id=ca \
    if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; \
    python -m pip install -r requirements-lock.txt

COPY visionedge ./visionedge
COPY inspect_cpu.py viewer.py ./

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1
ENTRYPOINT ["python", "-m", "visionedge"]
CMD ["--help"]
