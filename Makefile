.PHONY: install dev train triage api dashboard test lint format clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

train:
	python scripts/train_models.py

triage:
	python scripts/run_triage.py

api:
	uvicorn src.dentaml.api.app:create_app --factory --reload --host 0.0.0.0 --port 8000

dashboard:
	streamlit run src/dentaml/frontend/app.py --server.port 8501

test:
	pytest tests/ -v --cov=src/dentaml

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

clean:
	rm -rf models/*.joblib models/*.json __pycache__ .pytest_cache .mypy_cache .coverage htmlcov
