"""POST /constructions — grammatical constructions markup endpoint.

Independent from the /diagnose error pipeline: analyzes exactly the text it
receives (no correction, no GECToR) and returns constructions with character
offsets for frontend highlighting.
"""
import threading

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.config import MAX_TEXT_LENGTH
from app.constructions_analyzer import ConstructionsAnalyzer, ConstructionsResponse
from app.qwen_constructions import QwenConstructionsUnavailableError

router = APIRouter()

_analyzer: ConstructionsAnalyzer | None = None
_analyzer_lock = threading.Lock()


def _get_analyzer() -> ConstructionsAnalyzer:
    global _analyzer
    if _analyzer is None:
        with _analyzer_lock:
            if _analyzer is None:
                _analyzer = ConstructionsAnalyzer()  # loads spaCy on first request
    return _analyzer


class ConstructionsRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        examples=["She has been working here for five years."],
    )


@router.post(
    "/constructions",
    response_model=ConstructionsResponse,
    responses={
        200: {
            "content": {
                "application/json": {
                    "example": {
                        "text": "She has been working here for five years.",
                        "constructions": [
                            {
                                "type": "present_perfect_continuous",
                                "category": "tense",
                                "text": "has been working",
                                "start": 4,
                                "end": 20,
                                "source": "spacy",
                                "explanation": "Present Perfect Continuous: an activity that started in the past and continues (or has just stopped), emphasising duration.",
                                "example": "She has been working here for five years.",
                            }
                        ],
                    }
                }
            }
        }
    },
)
async def constructions(req: ConstructionsRequest) -> ConstructionsResponse:
    analyzer = _get_analyzer()
    try:
        # Synchronous work (spaCy + blocking HTTP); run off the event loop.
        return await run_in_threadpool(analyzer.analyze, req.text)
    except QwenConstructionsUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface analyzer errors as 502
        raise HTTPException(status_code=502, detail=f"Constructions analyzer error: {exc}") from exc
