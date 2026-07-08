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
GECTOR_BATCH_SIZE = int(os.environ.get("GECTOR_BATCH_SIZE", "32"))

# Qwen generation params
QWEN_TEMPERATURE = float(os.environ.get("QWEN_TEMPERATURE", "0.0"))
QWEN_NUM_PREDICT = int(os.environ.get("QWEN_NUM_PREDICT", "512"))
QWEN_PING_TIMEOUT_S = float(os.environ.get("QWEN_PING_TIMEOUT_S", "5"))

# Local API server
API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("API_PORT", "8000"))
MAX_TEXT_LENGTH = int(os.environ.get("MAX_TEXT_LENGTH", "20000"))
