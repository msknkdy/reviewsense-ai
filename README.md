# 7. ReviewSense AI – Müşteri Yorumlarından Duygu ve Şikâyet Analizi

**Sentiment and complaint analysis from customer reviews**

ReviewSense AI analyzes Turkish product reviews with a fine-tuned BERT model. It shows how positive the reviews of a product are, which features customers like or dislike, what they complain about most, and compares two products to help shoppers decide.

🔗 **Repository:** https://github.com/msknkdy/reviewsense-ai

---

## Purpose

Online products often have hundreds of reviews, and nobody can read them all. ReviewSense AI:

1. Classifies each review as **positive** or **negative**,
2. Finds which product **aspects** (camera, battery, price, ...) are praised or criticized,
3. Shows which topics the **complaints** focus on, with example sentences,
4. **Compares two products** and recommends one based on the user's priorities.

## Scope

**In scope**
- Binary (positive / negative) sentiment classification of Turkish product reviews
- Fine-tuning Turkish BERT (BERTurk) on a 235k-review dataset
- Keyword-based aspect detection with clause-level sentiment
- Complaint topic distribution and example complaints
- Comparison report and charts in a Streamlit app

**Out of scope**
- A neutral sentiment class (the dataset has none)
- Automatic scraping of e-commerce sites (reviews are provided as CSV files)
- Languages other than Turkish

## Features

| Feature | Description |
|---|---|
| Sentiment analysis | Each review is classified as positive or negative; the **positive review ratio** is calculated per product. |
| Aspect analysis | Reviews are split into clauses on punctuation and contrast words (*ama, fakat, ancak*), so "kamera iyi ama batarya kötü" gives Camera ✅ Battery ❌. |
| Complaint analysis | Negative clauses are grouped by topic, with their share and example sentences. |
| Comparison report | "If camera matters choose A, if battery matters choose B" style recommendation. |
| Web app | Product cards, ratio bars, complaint and aspect charts, CSV upload. |

## Dataset

[boun-tabilab/Turkish-Product-Reviews](https://huggingface.co/datasets/boun-tabilab/Turkish-Product-Reviews) on Hugging Face

| Split | Reviews |
|---|---|
| Train | ~165k |
| Validation | ~35.3k |
| Test | ~35.3k |
| **Total** | **235,165** |

- Columns: `text` (review), `label` (0 = negative, 1 = positive)
- Source: Fatih Barmanbay's [Turkish Product Reviews](https://huggingface.co/datasets/fthbrmnby/turkish_product_reviews); the splits were created by BOUN TabiLab.
- **Class imbalance:** 220,284 positive / 14,881 negative (~94% positive). Training uses **class weights**, and the best model is selected by **macro-F1** instead of accuracy.
- **Limitations:** the dataset has no product IDs or aspect labels, so the model only learns sentiment; product comparison runs on separately collected reviews.

## Method

```
Reviews (CSV) ──► split into clauses ──► detect aspects with keywords
      │                                           │
      ▼                                           ▼
BERTurk sentiment model ◄──────────── each clause is classified
      │                                           │
      ▼                                           ▼
Positive review ratio              Pros / cons / complaint topics
      └───────────────► Comparison report ◄──────┘
```

| Setting | Value |
|---|---|
| Base model | `dbmdz/bert-base-turkish-uncased` (safetensors revision `refs/pr/1`) |
| Training data | 60,000-review subset of the train split (3,755 negative / 56,245 positive) |
| Max length | 128 tokens |
| Epochs | 2 |
| Batch size | 32 |
| Learning rate | 2e-5 |
| Loss | Class-weighted cross-entropy |

### Results (test set, 35,275 reviews, 2,255 negative)

| Model | Accuracy | Macro-F1 | Negative recall | Negative precision |
|---|---|---|---|---|
| Baseline (always positive) | 0.9361 | 0.4835 | 0.0000 | – |
| **BERTurk (fine-tuned)** | **0.9617** | **0.8404** | **0.7038** | **0.6988** |

Per-class results of the fine-tuned model:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.6988 | 0.7038 | 0.7013 | 2,255 |
| Positive | 0.9798 | 0.9793 | 0.9795 | 33,020 |

**Takeaway:** accuracy alone hides the problem — a model that always says "positive" already gets 93.6%. Macro-F1 shows the real gain: from 0.48 to 0.84, and the model now finds 70% of the negative reviews the baseline misses entirely.

Validation results per epoch (the best model is selected by macro-F1, so epoch 2 is kept):

| Epoch | Accuracy | Macro-F1 | Negative recall |
|---|---|---|---|
| 1 | 0.9433 | 0.8046 | 0.8040 |
| 2 | 0.9618 | 0.8405 | 0.7166 |

Epoch 2 trades some negative recall for much better precision, which gives the higher macro-F1.

Training took about 3 hours on an Apple M2 MacBook Pro (PyTorch MPS backend).

## Project Structure

```
reviewsense-ai/
├── .github/
│   └── CODEOWNERS            # who reviews which folder
├── src/
│   ├── core/                 # model training and analysis engine
│   │   ├── train.py
│   │   ├── text_utils.py
│   │   └── analyzer.py
│   ├── backend/              # model loading and review services
│   │   ├── model_service.py
│   │   └── review_service.py
│   └── frontend/             # Streamlit page and UI components
│       ├── components.py
│       └── app.py
├── data/
│   └── ornek_yorumlar.csv    # demo data (not real reviews)
├── requirements.txt
├── CHANGELOG.md
└── README.md
```

## Getting Started

### 1. Install

```bash
git clone https://github.com/msknkdy/reviewsense-ai.git
cd reviewsense-ai
pip install -r requirements.txt
```

### 2. Train the model

On your own computer (from the project root; ~3 hours on an Apple M2, faster with an NVIDIA GPU):

```bash
python src/core/train.py
```

Or on Google Colab (T4 GPU):

```bash
!wget -q https://raw.githubusercontent.com/msknkdy/reviewsense-ai/main/src/core/train.py
!pip install -q transformers datasets accelerate scikit-learn
!python train.py
```

The model is saved to `reviewsense-model/` (~400 MB). Put this folder in the project root; it is not stored in the repository.

### 3. Run the app

```bash
streamlit run src/frontend/app.py
```

The app opens with `data/ornek_yorumlar.csv`. To use your own reviews, upload a CSV with `urun` and `yorum` columns from the sidebar:

```csv
urun,yorum
Telefon A,kamera harika ama şarj çabuk bitiyor
Telefon B,fiyat performans ürünü tavsiye ederim
```

## Team

| Name | Role | Responsible for |
|---|---|---|
| Ekin Eryiğit | Project lead · Core | Project setup, model training, analysis engine, data, documentation, code review |
| Umut Özcan | Backend | Model service, review service |
| Azra Erbaş | Frontend | Streamlit page, UI components |

## Development Workflow

- `main` always holds working code.
- Backend and frontend are developed in their own branches (`feature/backend`, `feature/frontend`) and merged into `main` through **pull requests** reviewed by the code owners in `.github/CODEOWNERS`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):

| Prefix | Use |
|---|---|
| `feat:` | New feature |
| `fix:` | Bug fix |
| `docs:` | Documentation |
| `data:` | Data files |
| `refactor:` | Code change without new behavior |
| `chore:` | Setup, configuration, dependencies |

## Project History

- Version-based changes: [CHANGELOG.md](CHANGELOG.md)
- Every development step: [commit history](https://github.com/msknkdy/reviewsense-ai/commits/main)
- Merged work of each team member: [pull requests](https://github.com/msknkdy/reviewsense-ai/pulls?q=is%3Apr)

## AI Assistance

Parts of the code skeleton and documentation were drafted with the help of an AI assistant (Claude by Anthropic) and reviewed, adapted and tested by the team.

## Future Work

- Replace keyword-based aspect detection with an aspect-based sentiment model or an LLM
- Add a neutral class
- Generate the comparison report with an LLM
- Extend the aspect dictionary for other product categories
