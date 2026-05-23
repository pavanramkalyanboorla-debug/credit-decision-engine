.PHONY: train test run-ui run-api docker-build

train:
	uv run python -m src.modeling

test:
	uv run pytest tests/

run-ui:
	uv run streamlit run src/streamlit_app.py

run-api:
	uv run uvicorn src.serving_api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t credit-decision-engine .