.PHONY: help install run test test-constructions health clean

# Host/port come from .env (gitignored); these are the fallbacks.
-include .env
API_HOST ?= 127.0.0.1
API_PORT ?= 8000

help:
	@echo "Hybrid GEC Service (GECToR + Qwen)"
	@echo ""
	@echo "Usage:"
	@echo "  make install             Install dependencies"
	@echo "  make run                 Start FastAPI server ($(API_HOST):$(API_PORT))"
	@echo "  make test                Run end-to-end error-pipeline test"
	@echo "  make test-constructions  Run constructions acceptance suite"
	@echo "  make health              Check server health"
	@echo "  make clean               Remove .pyc and cache files"

install:
	python3 -m venv .venv
	.venv/bin/pip install -q --upgrade pip
	.venv/bin/pip install -q -r requirements.txt
	.venv/bin/python -m spacy download -q en_core_web_sm
	@test -f .env || cp .env.example .env

run:
	.venv/bin/uvicorn app.main:app --host $(API_HOST) --port $(API_PORT)

test:
	.venv/bin/python test_hybrid.py

test-constructions:
	.venv/bin/python test_constructions.py

health:
	curl -s http://$(API_HOST):$(API_PORT)/health | .venv/bin/python -m json.tool

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
