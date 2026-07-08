"""Local GECToR model: fast first-pass corrector for structural errors."""
import contextlib
import io
import os
from typing import List

from gector import GECToR, load_verb_dict, predict
from transformers import AutoTokenizer

from app.config import (
    GECTOR_BATCH_SIZE,
    GECTOR_KEEP_CONFIDENCE,
    GECTOR_MIN_ERROR_PROB,
    GECTOR_MODEL_ID,
    GECTOR_N_ITERATIONS,
)

VERB_DICT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "verb-form-vocab.txt")


class GectorCorrector:
    def __init__(self, model_id: str = GECTOR_MODEL_ID):
        self.model = GECToR.from_pretrained(model_id).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.encode, self.decode = load_verb_dict(VERB_DICT_PATH)

    def correct(self, sentences: List[str]) -> List[str]:
        if not sentences:
            return []
        # gector.predict prints per-iteration progress; keep our output clean
        with contextlib.redirect_stdout(io.StringIO()):
            return predict(
                self.model,
                self.tokenizer,
                sentences,
                self.encode,
                self.decode,
                keep_confidence=GECTOR_KEEP_CONFIDENCE,
                min_error_prob=GECTOR_MIN_ERROR_PROB,
                n_iteration=GECTOR_N_ITERATIONS,
                batch_size=GECTOR_BATCH_SIZE,
            )
