FROM ghcr.io/astral-sh/uv:0.14.0-python3.11-trixie-slim
RUN uv pip install --system mlflow==3.18.2 psycopg2-binary
