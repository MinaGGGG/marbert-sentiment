# Arabic Sentiment Analysis with MARBERT

An end-to-end PyTorch and Hugging Face re-implementation and architectural study of **MARBERT** (*ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*, Abdul-Mageed et al., ACL-IJCNLP 2021) for Arabic sentiment analysis. The project benchmarks MARBERT against a BiLSTM baseline, evaluates systematic architectural improvements across multiple random seeds, and includes a linguistic Quality Assurance (QA) suite alongside an interactive Gradio demo.

---

## 1. Project Overview & Scope

* **Pre-trained Backbone:** `UBC-NLP/MARBERT` (BERT-base architecture: 12 Transformer encoder layers, 768 hidden dimension, 12 self-attention heads, 3072 feed-forward dimension, ~163M parameters, 100K WordPiece vocabulary pre-trained on 1B Arabic tweets covering Modern Standard Arabic and multiple Arabic dialects).
* **Primary Dataset (`SAtour`):** 2,283 deduplicated Arabic short texts (*SAtour: a dataset with zero-shot automatic labelling for Arabic short-text sentiment analysis*) across 3 human-labelled sentiment classes (`negative`, `neutral`, `positive`; the `sentiment` column is used, the `zeroshotlabelling` column is a model prediction and is ignored), deterministically split **80/10/10** (`1,826` train / `228` validation / `229` test; class distribution in train: `585` negative, `668` neutral, `573` positive).
* **Paper Reference Benchmarks (`ArSAS`):**
  * `ArSAS` (3-class Arabic tweet sentiment dataset, `93.00%` F1-PN) is the closest paper dataset to SAtour (tweets, 3 classes) and serves as the reference for `F1-PN` comparisons.
  * `HARD` (binary hotel reviews, `96.17%` accuracy) remains in `paper_reference/sa_results.json` but is no longer domain-aligned.
* **Experimental Rigor:**
  * Strict data leakage prevention: deduplication prior to stratified splitting (`seed=42`), validation-only model selection (`F1-PN`), and single-pass evaluation on the held-out test set.
  * Multi-seed statistical reporting (`mean ± std` across seeds `1, 2, 3`) for the baseline paper recipe versus the top-performing architectural variant.

---

## 2. Model Architecture & Baseline

```text
Raw Arabic Review Text
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Preprocessing (src/preprocess.py)                           │
│ • Strip Arabic diacritics (Tashkeel) & Tatweel              │
│ • Normalize URLs, @mentions, and #hashtags -> URL/USER/TAG  │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ WordPiece Tokenizer (UBC-NLP/MARBERT, 100K Vocab)            │
│ • Dynamic batch padding (max_len = 256 tokens)              │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ MARBERT Encoder (12 Transformer Layers, H=768, A=12)        │
│ • Token Embeddings (100K × 768) + Positional Embeddings     │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Sequence Pooling Strategy (src/models.py)                   │
│ • Paper Recipe: Pooled [CLS] token (cls_pooler)             │
│ • Improved (v4_extras): Attention-masked Mean Pooling       │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Classification Head                                         │
│ • Dropout (p = 0.1) ──► Linear Projection (768 ──► 3)       │
└─────────────────────────────────────────────────────────────┘
```

### BiLSTM Baseline (`src/models.py` -> `BiLSTMClassifier`)
To establish a non-Transformer reference on the identical stratified split (`src/run_baseline.py`), we implemented a single-layer bidirectional LSTM:
* **Architecture:** Embedding Layer (`128d`) -> 1-layer Bidirectional LSTM (`hidden_size=128` per direction, `256` concatenated) -> Last Forward/Backward Hidden-State Concatenation -> Dropout (`p = 0.3`) -> Linear Classifier (`256 -> 3`).
* **Training Settings:** `configs/baseline_bilstm.yaml` (`batch_size=32`, `max_len=256`, Adam `lr=1e-3`, 20 epochs, no early stopping, best epoch chosen on validation F1-PN), the same batch size and maximum length as the MARBERT paper recipe.

---

## 3. Architectural Ablations & Improvements

Because MARBERT was pre-trained exclusively with Masked Language Modeling (MLM) and **without** Next Sentence Prediction (NSP), its `[CLS]` pooler projection layer is randomly initialized during fine-tuning. We systematically evaluated four incremental modifications (`configs/v1_*.yaml` – `v4_*.yaml`):

| Variant | Configuration Changes | Technical Hypothesis |
| :--- | :--- | :--- |
| **`paper`** | `cls_pooler`, Adam (`lr=2e-6`), constant LR, `25` epochs | Reproduces the architecture and optimizer recipe from Abdul-Mageed et al. (2021). |
| **`v1_mean_pool`** | Replaces `cls_pooler` with `mean` token pooling | Averages contextualized representations across all non-padding tokens, bypassing the untrained NSP pooler. |
| **`v2_lr_schedule`** | AdamW (`lr=2e-5`), weight decay `0.01`, `10%` linear warmup + decay, `15` epochs | Accelerates convergence and stabilizes early transformer attention updates compared to constant `2e-6`. |
| **`v3_combined`** | Combines `v1_mean_pool` + `v2_lr_schedule` | Captures both full-sequence contextual pooling and modern AdamW scheduling. |
| **`v4_extras`** | `v3_combined` + Layer-Wise Learning Rate Decay (`0.9`) + Label Smoothing (`0.1`) | Preserves general Arabic representations in lower encoder layers while reducing overconfidence on noisy labels. |

**Two-Stage Evaluation Protocol (`scripts/run_bonus.sh`):**
1. **Stage 1 (Validation Screening):** All variants are trained with `seed=42` and evaluated strictly on the validation set (`--no-test`). `src/select_variant.py` selects the top variant by validation **F1-PN**.
2. **Stage 2 (Multi-Seed Benchmarking):** The `paper` recipe and the selected variant are each trained across 3 independent seeds (`1, 2, 3`), evaluated once on the held-out test set, and aggregated into `results/processed/summary.md`.

> **Results status:** the numbers previously reported in this README were measured on the old hotel-review dataset (HTL) and are no longer valid. Re-run the experiments on SAtour and copy the new figures from `results/processed/summary.md`.

---

## 4. Paper Alignment & Documented Deviations

`configs/paper.yaml` uses the reference values from Abdul-Mageed et al. (2021) **unchanged** (`batch_size=32`, `max_len=256`, Adam `lr=2e-6`, `25` epochs, best epoch chosen on validation F1-PN); no command-line overrides are needed.

| Hyperparameter / Aspect | Paper Specification (ACL-IJCNLP 2021) | This project (`configs/paper.yaml`) | Note |
| :--- | :--- | :--- | :--- |
| **Batch Size** | `32` | `32` | Exact match. |
| **Max Sequence Length** | `256` | `256` | Exact match (SAtour texts are short, median 14 words, so almost nothing is truncated). |
| **Optimizer & LR** | Adam (`lr=2e-6`), constant LR | Adam (`lr=2e-6`), constant LR | Exact match. |
| **Epochs & Selection** | `25` epochs, best on dev | `25` epochs, best on validation **F1-PN** | Exact match; validation-only selection avoids test-set leakage. |
| **Preprocessing & Head** | Strip diacritics; `URL`/`USER`/`HASHTAG`; `[CLS]` + Dropout `0.1` + Linear | Identical (`src/preprocess.py`, `src/models.py`) | Implemented in PyTorch + Hugging Face with `fp16` mixed precision and dynamic padding. |
| **Training Runtime** | ~2 hours target budget | to be measured on SAtour | Notebook 02 times one epoch on the full training set and extrapolates. |

---

## 5. Repository Structure

```text
marbert-sentiment/
├── app/
│   └── demo.py                 # Gradio web interface with multi-checkpoint dropdown support
├── configs/
│   ├── paper.yaml              # Reference MARBERT fine-tuning recipe
│   ├── v1_mean_pool.yaml       # Ablation 1: Mean token pooling
│   ├── v2_lr_schedule.yaml     # Ablation 2: AdamW (lr=2e-5) + linear warmup/decay
│   ├── v3_combined.yaml        # Ablation 3: Mean pooling + LR schedule
│   ├── v4_extras.yaml          # Ablation 4: Combined + LLRD (0.9) + Label Smoothing (0.1)
│   └── baseline_bilstm.yaml    # BiLSTM baseline hyperparameters
├── data/
│   └── processed/
│       ├── stats.json          # Verified split counts and class distributions (2,283 texts)
│       └── labels.json         # Label-to-ID mapping (negative, neutral, positive)
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_marbert_paper_recipe.ipynb
│   ├── 03_bilstm_baseline.ipynb
│   ├── 04_bonus_improve_the_model.ipynb
│   └── 05_results_and_demo.ipynb
├── paper_reference/            # Benchmark metrics from Abdul-Mageed et al. (2021) Tables 3–4
├── results/                    # Saved metrics, learning curves, confusion matrices & summary tables
├── scripts/
│   ├── run_bonus.sh            # End-to-end validation screening and 3-seed evaluation script
│   └── make_tiny_model.py      # Local tiny-BERT generator for offline unit/smoke testing
├── src/
│   ├── preprocess.py           # Arabic text cleaning & normalization
│   ├── prepare_data.py         # Deduplication & stratified 80/10/10 dataset splitting
│   ├── data.py                 # PyTorch Dataset & dynamic collation
│   ├── models.py               # MarbertClassifier & BiLSTMClassifier model definitions
│   ├── engine.py               # GPU fp16 training loop, validation tracking & single-pass testing
│   ├── evaluation.py           # Metric computation & confusion matrix visualization
│   ├── run_experiment.py       # CLI entry point for MARBERT experiments (supports --set overrides)
│   ├── run_baseline.py         # CLI entry point for BiLSTM baseline
│   ├── select_variant.py       # Automated validation-based model selection
│   ├── summarize.py            # Multi-seed mean ± std report generator
│   └── utils.py                # Deterministic seeding & YAML config loading
├── testing/                    # Linguistic QA test suite & error analysis
├── README.md
└── requirements.txt
```

---

## 6. Installation & Quickstart

### 1. Environment Setup
```bash
git clone https://github.com/MinaGGGG/marbert-sentiment.git
cd marbert-sentiment
pip install -r requirements.txt   # requires gradio>=4.44 for RTL textbox support in app/demo.py
```

### 2. Data Preparation
```bash
git clone https://github.com/sbasabain/SAtour-A-dataset-with-Zero-shot-automatic-labelling-for-Arabic-short-text-Sentiment-Analysis data/raw/satour
python -m src.prepare_data \
    --input "data/raw/satour/SAtour with zero-shot_Prediction.xlsx" \
    --text-col text \
    --label-col sentiment \
    --label-map "Positive:positive,Neutral:neutral,Negative:negative" \
    --out-dir data/processed
```
Verified split statistics and class counts are recorded in `data/processed/stats.json`.

### 3. Training & Evaluation Commands
```bash
# Train MARBERT with the paper's recipe (batch_size=32, max_len=256 come from the config)
python -m src.run_experiment --config configs/paper.yaml --seed 1

# Train the BiLSTM baseline on the identical split
python -m src.run_baseline --config configs/baseline_bilstm.yaml --seed 1

# Execute Stage 1 ablation screening + Stage 2 multi-seed benchmarking
bash scripts/run_bonus.sh

# Generate aggregated multi-seed summary tables (ArSAS is the closest paper reference: tweets, 3 classes, F1-PN)
python -m src.summarize --experiments paper v4_extras baseline_bilstm --seeds 1 2 3 --paper-dataset ArSAS
```

---

## 7. Interactive Gradio Demo & Linguistic QA Suite

### Launching the Web Demo
Because model weight files (~650 MB) are excluded from Git via `.gitignore`, train and save a checkpoint first before launching the demo from a fresh clone (requires `gradio>=4.44` for native RTL Arabic input support):

```bash
# 1. Train and save the winning v4_extras model weights
python -m src.run_experiment --config configs/v4_extras.yaml --seed 1 --save-model

# 2. Launch the Gradio web interface (also supports switching to results/processed/paper/seed_42/model)
python -m app.demo --model-dir results/processed/v4_extras/seed_1/model
```
*(Pass `--share` in cloud environments such as Colab or Kaggle to generate a public link. If multiple saved checkpoints exist locally, the Gradio UI dropdown allows switching between them seamlessly.)*

### Quality Assurance & Error Analysis (`testing/`)
Beyond aggregate test metrics, the model was audited against linguistic test scenarios in `testing/` covering:
* **Dialectal Generalization:** Modern Standard Arabic (MSA), Egyptian, Gulf, Levantine, and out-of-domain Maghrebi texts.
* **Complex Linguistic Phenomena:** Double negation, exclusive negation (`مفيش ... غير`), mixed-polarity contrastive clauses (`لكن`, `رغم`), and sarcastic praise.
* **Robustness & Edge Cases:** Purely factual/neutral statements, emoji-only inputs, Arabic–English code-switching, and out-of-distribution (OOD) gibberish/symbols.

---

## 8. References

1. Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (ACL-IJCNLP 2021).
2. SAtour: a dataset with zero-shot automatic labelling for Arabic short-text sentiment analysis. https://github.com/sbasabain/SAtour-A-dataset-with-Zero-shot-automatic-labelling-for-Arabic-short-text-Sentiment-Analysis