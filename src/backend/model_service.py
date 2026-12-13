"""
Backend - model service.
Loads the fine-tuned sentiment model once and exposes a simple classify() function.
"""
from pathlib import Path

from transformers import pipeline

POSITIVE_LABEL = "pozitif"   # label name set in src/core/train.py
MAX_LEN = 128
BATCH_SIZE = 32


def load_classifier(model_dir):
    """Return classify(texts) -> list[int] (1=positive, 0=negative)."""
    model_dir = Path(model_dir)

    clf = pipeline("text-classification", model=str(model_dir), tokenizer=str(model_dir),
                   truncation=True, max_length=MAX_LEN)

    def classify(texts):
        texts = list(texts)
        if not texts:
            return []
        out = clf(texts, batch_size=BATCH_SIZE)
        return [1 if o["label"] == POSITIVE_LABEL else 0 for o in out]

    return classify
