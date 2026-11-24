.PHONY: install dev test lint fmt ingest serve eval-retrieval eval-ragas docker

install:
	pip install -e ".[rerank]"

dev:
	pip install -e ".[rerank,eval,dev]"

test:
	ESS_TRACING=false pytest -q

lint:
	ruff check . && ruff format --check .

fmt:
	ruff format . && ruff check --fix .

ingest:
	ess ingest

serve:
	ess serve

eval-retrieval:
	python -m eval.retrieval_eval

eval-ragas:
	python -m eval.ragas_eval

docker:
	docker compose up --build
