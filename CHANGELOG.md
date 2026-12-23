# Changelog

All notable changes to this project are listed here by version. See the commit history for details.

## [Unreleased]
- Collect real product reviews and add them to `data/`
- Replace keyword-based aspect detection with an aspect-based sentiment model

## [0.1.0] - 2026-12-23
### Added
- Project setup: `requirements.txt`, `.gitignore` and `.github/CODEOWNERS`
- **Core** (`src/core/`)
  - `train.py`: BERTurk fine-tuning with class-weighted loss, model selection by macro-F1 and an always-positive baseline
  - `text_utils.py`: Turkish-aware lowercasing, clause splitting and aspect keyword detection
  - `analyzer.py`: positive review ratio, aspect-based pros/cons, complaint analysis and comparison report
- **Backend** (`src/backend/`)
  - `model_service.py`: loads the trained model (GPU if available) and exposes `classify()`
  - `review_service.py`: reads and validates review CSV files, compares two products
- **Frontend** (`src/frontend/`)
  - `components.py`: product cards, comparison report, complaint section and charts
  - `app.py`: Streamlit page with CSV upload and product selection
- Sample demo data (`data/ornek_yorumlar.csv`)
- README with test results: accuracy 0.9617, macro-F1 0.8404, negative recall 0.7038 (baseline macro-F1 0.4835)

### Fixed
- `CODEOWNERS` moved to `.github/` and the frontend owner's username corrected
- Training script restored after a truncated commit
- Model selection uses macro-F1 instead of accuracy (accuracy is misleading on the ~94% positive data)
- BERTurk weights are loaded from the safetensors revision, because PyTorch >= 2.6 refuses the legacy `pytorch_model.bin`
