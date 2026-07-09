"""FastAPI server exposing the hybrid GEC pipeline.

Run:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.config import MAX_TEXT_LENGTH
from app.constructions_api import router as constructions_router
from app.pipeline import HybridPipeline
from app.qwen_client import QwenUnavailableError

pipeline: HybridPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = HybridPipeline()  # load GECToR + ERRANT once at startup
    yield


app = FastAPI(title="Hybrid GEC Service (GECToR + Qwen)", lifespan=lifespan)
app.include_router(constructions_router)


class DiagnoseRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        examples=["She dont like apples and I goes to school yesterday."],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"text": "She dont like apples and I goes to school yesterday."}
            ]
        }
    }


@app.get(
    "/health",
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "status": "ok",
                        "gector_loaded": True,
                        "qwen_reachable": True,
                    }
                }
            }
        }
    },
)
async def health():
    qwen_ok = pipeline.qwen.ping() if pipeline else False
    return {
        "status": "ok" if pipeline else "loading",
        "gector_loaded": pipeline is not None,
        "qwen_reachable": qwen_ok,
    }


@app.post(
    "/diagnose",
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "original_text": "She dont like apples and I goes to school yesterday.",
                        "sentences": [
                            "She dont like apples and I goes to school yesterday."
                        ],
                        "corrections": {
                            "gector": "She doesn't like apples and I went to school yesterday.",
                            "qwen": "She doesn't like apples and I went to school yesterday.",
                        },
                        "errors": [
                            {
                                "sentence_index": 0,
                                "original": "dont",
                                "corrected": "doesn't",
                                "found_by": ["gector", "qwen"],
                                "conflict": False,
                            }
                        ],
                        "stats": {
                            "total_errors": 2,
                            "found_by_gector": 2,
                            "found_by_qwen": 2,
                            "found_by_both": 2,
                            "conflicts": 0,
                        },
                        "timing": {
                            "gector_s": 0.412,
                            "qwen_s": 1.203,
                            "total_s": 1.615,
                        },
                    }
                }
            }
        }
    },
)
async def diagnose_hybrid(req: DiagnoseRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models are still loading")
    try:
        # The pipeline is synchronous (torch + blocking HTTP); run off the event loop.
        return await run_in_threadpool(pipeline.diagnose, req.text)
    except QwenUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface pipeline errors as 502
        raise HTTPException(status_code=502, detail=f"Pipeline error: {exc}") from exc
