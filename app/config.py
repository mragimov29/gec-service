"""Configuration for the hybrid GEC service."""
import os

# Remote Ollama server (GPU machine)
OLLAMA_HOST = os.environ.get("OLLAMA_HOST_URL", "http://192.168.68.91:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")
OLLAMA_TIMEOUT_S = float(os.environ.get("OLLAMA_TIMEOUT_S", "60"))

# GECToR model (loaded locally, downloaded from HuggingFace on first run)
GECTOR_MODEL_ID = os.environ.get("GECTOR_MODEL_ID", "gotutiyan/gector-roberta-base-5k")
GECTOR_KEEP_CONFIDENCE = float(os.environ.get("GECTOR_KEEP_CONFIDENCE", "0.0"))
GECTOR_MIN_ERROR_PROB = float(os.environ.get("GECTOR_MIN_ERROR_PROB", "0.0"))
GECTOR_N_ITERATIONS = int(os.environ.get("GECTOR_N_ITERATIONS", "5"))

# Local API server
API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("API_PORT", "8000"))
