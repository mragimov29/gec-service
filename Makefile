.PHONY: help install run test health clean

help:
	@echo "Hybrid GEC Service (GECToR + Qwen)"
	@echo ""
	@echo "Usage:"
	@echo "  make install    Install dependencies"
	@echo "  make run        Start FastAPI server (port 8000)"
	@echo "  make test       Run end-to-end test with summary tables"
	@echo "  make health     Check server health"
	@echo "  make clean      Remove .pyc and cache files"

install:
	python3 -m venv .venv
	.venv/bin/pip install -q --upgrade pip
	.venv/bin/pip install -q -r requirements.txt
	.venv/bin/python -m spacy download -q en_core_web_sm

run:
	.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

test:
	.venv/bin/python test_hybrid.py

health:
	curl -s http://127.0.0.1:8000/health | .venv/bin/python -m json.tool

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
