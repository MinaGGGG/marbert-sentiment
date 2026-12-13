# MARBERT Arabic Tourism Sentiment Analysis

PyTorch and Hugging Face re-implementation and improvement of **MARBERT** (*ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*, Abdul-Mageed et al., ACL-IJCNLP 2021 — [ACL Anthology](https://aclanthology.org/2021.acl-long.551/)) applied to **SAtour** (Saudi tourism and Riyadh Season Arabic tweets).

## Project Overview

1. **Course Baseline (`LSTMClassifier`)**: 1-layer LSTM (`128d` word embeddings, `128d` hidden, `570,883` params) trained from scratch on `SAtour`.
2. **Paper Reproduction (`MARBERTClassifier`)**: Fine-tuning `UBC-NLP/MARBERT` (`162,843,651` params) matching Section 3.4 of the paper (`max_length=256`, `batch_size=32`, `lr=2e-6`, `Adam`, `25` epochs).
3. **Improved Model (`ImprovedMARBERTClassifier`, `bilstm_msd`)**: Replaces `[CLS]` pooling with a 1-layer BiLSTM + masked mean/max pooling + LayerNorm + 5-branch multi-sample dropout (`0.3`), trained with `AdamW`, cosine warmup (10%), layer-wise LR decay (`0.95`), and label smoothing (`0.05`) (`max_length=128`, `15` epochs), selected on the validation set.

## Dataset (`SAtour`)

* **Public Links**:
  * [SAtour GitHub Repository](https://github.com/sbasabain/SAtour-A-dataset-with-Zero-shot-automatic-labelling-for-Arabic-short-text-Sentiment-Analysis)
  * [Napier Repository Record](https://napier-repository.worktribe.com/output/3036363/satour-sentiment-analysis-of-saudi-arabia-tourism-tweets)
  * [Associated Paper (Expert Systems, DOI)](https://doi.org/10.1111/exsy.70030)
  * Local raw file: `datasets/raw/SAtour with zero-shot_Prediction.xlsx`
* **Cleaning & Split**: `2,293` raw tweets -> `10` exact duplicates removed before splitting -> **`2,283` unique tweets** (`Negative`: 731, `Neutral`: 835, `Positive`: 717).
* **Stratified 80/10/10 Split (`seed=42`)**: **`1,826` Train / `228` Validation / `229` Test** (saved in `datasets/processed/`).
* **Light Preprocessing (Paper Section 3.1.2)**: Strips diacritics, replaces URLs/`@mentions`/`#hashtags` with `URL`/`USER`/`HASHTAG`, and ignores the pre-existing zero-shot prediction columns during training.

## Project Structure

```text
.
├── DL Project Guidelines                                   # Course project guidelines
├── datasets/
│   ├── raw/SAtour with zero-shot_Prediction.xlsx           # Raw SAtour dataset (2,293 tweets)
│   └── processed/{train,val,test}.csv                      # Deduplicated stratified 80/10/10 splits
├── src/
│   ├── utils.py                                            # Seed fixing & Section 3.1.2 preprocessing
│   ├── metrics.py                                          # Accuracy, F1^PN, Macro F1, confusion matrices, plots
│   ├── prepare_data.py                                     # Deduplication, preprocessing, 80/10/10 splitting
│   ├── models.py                                           # 1-Layer LSTM, Paper MARBERT, Improved MARBERT
│   ├── train_baseline.py                                   # Course baseline training script
│   ├── train_transformer.py                                # Paper MARBERT & Improved MARBERT training script
│   ├── run_bonus_pipeline.py                               # Validation-only ablation + 3-seed bonus runner
│   └── evaluate_all.py                                     # 3-seed aggregation & comparison plots
├── results/
│   ├── summary_report.json                                 # Unified 3-seed metrics
│   ├── data_summary.json                                   # Dataset split statistics
│   ├── val_ablation.json                                   # Validation-only candidate sweep
│   ├── plots/                                              # Generated training curves, CMs, and charts
│   └── runs/                                               # Individual per-seed JSONs
├── checkpoints/                                            # Saved checkpoints for app.py (gitignored)
├── app.py                                                  # Interactive Gradio demo comparing all 3 models
├── pyproject.toml
├── uv.lock
└── REPORT.md                                               # Complete project report
```

## Setup

Using `uv` with `pyproject.toml` and `uv.lock`:

```bash
uv sync
```

Or using `pip` with `requirements.txt`:

```bash
pip install -r requirements.txt`
```


Or activate the virtual environment directly after syncing:

* **Windows (PowerShell)**: `.venv\Scripts\Activate.ps1`
* **Linux / macOS**: `source .venv/bin/activate`

## How to Reproduce

1. **Prepare the dataset** (deduplicate and create fixed stratified 80/10/10 splits):
   ```bash
   python -m src.prepare_data
   ```
2. **Train the simple course baseline (1-Layer LSTM)**:
   ```bash
   python -m src.train_baseline --seed 42 --epochs 25
   ```
3. **Train the Paper MARBERT reproduction across 3 seeds** (`max_length=256`, `batch_size=32`, `lr=2e-6`, `epochs=25`, `Adam`):
   ```bash
   python -m src.train_transformer --mode paper --seeds 42 123 2024 --epochs 25 --batch-size 32 --max-length 256 --lr 2e-6
   ```
4. **Run the validation ablation, 3-seed Improved MARBERT, and result aggregation**:
   ```bash
   python -m src.run_bonus_pipeline
   ```
5. **Re-generate summary JSON and comparison plots anytime**:
   ```bash
   python -m src.evaluate_all
   ```

## Run the Interactive Demo App

```bash
python app.py
```

Open `http://localhost:7860` in your browser to compare predictions and class probabilities across **Baseline 1-Layer LSTM**, **Paper MARBERT**, and **Improved MARBERT**.

## Key Test Results on SAtour (229 Test Tweets)

| Model | Test Accuracy | Test F1^PN (Paper) | Test Macro F1 |
|---|---:|---:|---:|
| Pre-existing Zero-Shot Column (Reference) | 47.60% | 57.50% | 44.34% |
| Baseline: 1-Layer LSTM (`seed=42`) | 59.83% | 61.33% | 59.88% |
| Paper MARBERT (`seed=42`) | 74.67% | 78.43% | 74.66% |
| **Paper MARBERT (3-seed mean +/- std)** | **77.00 +/- 1.79%** | **79.50 +/- 0.89%** | **77.08 +/- 1.85%** |
| Improved MARBERT (`bilstm_msd`, `seed=42`) | 79.48% | 80.98% | 79.63% |
| **Improved MARBERT (`bilstm_msd`, 3-seed mean +/- std)** | **79.48 +/- 0.36%** | **81.58 +/- 0.43%** | **79.60 +/- 0.42%** |
