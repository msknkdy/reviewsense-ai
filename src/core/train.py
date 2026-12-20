"""
ReviewSense AI - Step 1: Train the sentiment analysis model
Run on Google Colab (Runtime > Change runtime type > T4 GPU).
Upload src/core/train.py to Colab, then:

    !pip install -q transformers datasets accelerate scikit-learn
    !python train.py

Output: ./reviewsense-model folder (used by the backend model service).
"""
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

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

# Class imbalance (~94% positive): the minority class (negative) gets a higher weight
class_weights = torch.tensor(len(train_ds) / (2 * counts), dtype=torch.float)
print("Class weights:", class_weights.tolist())

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)


train_tok = train_ds.map(tokenize, batched=True, remove_columns=["text"])
val_tok = val_ds.map(tokenize, batched=True, remove_columns=["text"])
test_tok = test_ds.map(tokenize, batched=True, remove_columns=["text"])

# ---------------- Model ----------------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={0: "negatif", 1: "pozitif"},
    label2id={"negatif": 0, "pozitif": 1},
)


class WeightedTrainer(Trainer):
    """Adds class weights to the loss function."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(outputs.logits.device))
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "negatif_recall": recall_score(labels, preds, pos_label=0),
    }


# 10% of training steps as warmup (works on both transformers 4.x and 5.x)
warmup_steps = int(0.1 * EPOCHS * -(-len(train_tok) // BATCH))

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH * 2,
    learning_rate=LR,
    weight_decay=0.01,
    warmup_steps=warmup_steps,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",  # not accuracy! it
