"""FastAPI server exposing the hybrid GEC pipeline.

Run:
    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.pipeline import HybridPipeline

pipeline: HybridPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = HybridPipeline()  # load GECToR + ERRANT once at startup
    yield


app = FastAPI(title="Hybrid GEC Service (GECToR + Qwen)", lifespan=lifespan)


class DiagnoseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


@app.get("/health")
async def health():
    qwen_ok = pipeline.qwen.ping() if pipeline else False
    return {
        "status": "ok" if pipeline else "loading",
        "gector_loaded": pipeline is not None,
        "qwen_reachable": qwen_ok,
    }


@app.post("/diagnose-hybrid")
async def diagnose_hybrid(req: DiagnoseRequest):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models are still loading")
    try:
        # The pipeline is synchronous (torch + blocking HTTP); run off the event loop.
        return await run_in_threadpool(pipeline.diagnose, req.text)
    except Exception as exc:  # noqa: BLE001 — surface pipeline errors as 502
        raise HTTPException(status_code=502, detail=f"Pipeline error: {exc}") from exc
