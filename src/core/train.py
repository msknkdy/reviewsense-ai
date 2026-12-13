"""
ReviewSense AI - Step 1: Train the sentiment analysis model
Run on Google Colab (Runtime > Change runtime type > T4 GPU).
Upload src/core/train.py to Colab, then:

    !pip install -q transformers datasets accelerate scikit-learn
    !python train.py

Output: ./reviewsense-model folder (used by the backend model service).
"""
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

# ---------------- Settings ----------------
MODEL_NAME = "dbmdz/bert-base-turkish-uncased"  # data is all lowercase -> an uncased model fits
OUTPUT_DIR = "reviewsense-model"
MAX_LEN = 128
TRAIN_LIMIT = 60_000   # Subset for quick experiments. Set to None to use all data (165k, ~3x slower).
EPOCHS = 2
BATCH = 32
LR = 2e-5
SEED = 42

# ---------------- Data ----------------
ds = load_dataset("boun-tabilab/Turkish-Product-Reviews")  # columns: text, label (0=negative, 1=positive)
train_ds = ds["train"].shuffle(seed=SEED)
if TRAIN_LIMIT:
    train_ds = train_ds.select(range(min(TRAIN_LIMIT, len(train_ds))))
val_ds, test_ds = ds["validation"], ds["test"]

counts = np.bincount(train_ds["label"], minlength=2)
print(f"Training set: {len(train_ds)} reviews | negative={counts[0]} positive={counts[1]}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)


train_tok = train_ds.map(tokenize, batched=True, remove_columns=["text"])
val_tok = val_ds.map(tokenize, batched=True, remove_columns=["text"])
test_tok = test_ds.map(tokenize, batched=True, remove_columns=["text"])
