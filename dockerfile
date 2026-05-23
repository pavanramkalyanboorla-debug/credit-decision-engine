FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock* ./
RUN pip install uv && uv sync --frozen --no-dev

COPY src/ ./src/
COPY artifacts/ ./artifacts/
COPY data/ ./data/
COPY tests/ ./tests/

EXPOSE 7860
CMD ["uv", "run", "streamlit", "run", "src/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]