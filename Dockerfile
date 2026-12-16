FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/* || true

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    EVOGIT_STATE_DIR=/workspace/.evogit_state/season

COPY pyproject.toml README.md LICENSE app.py ./
COPY assets ./assets
COPY docs ./docs
COPY src ./src
COPY benchmarks ./benchmarks
COPY tests ./tests

RUN pip install --no-cache-dir -e .

EXPOSE 7860

CMD ["python", "app.py"]
