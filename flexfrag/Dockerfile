FROM python:3.10.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace/flexfrag

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests
COPY schemas ./schemas
COPY examples ./examples

RUN python -m pip install --no-cache-dir \
        pip==24.3.1 \
        setuptools==75.8.0 \
        wheel==0.45.1 \
    && python -m pip install --no-cache-dir -e ".[dev]"

CMD ["pytest", "-q"]
