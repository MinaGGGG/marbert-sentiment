# Arabic Sentiment Analysis with MARBERT

An end-to-end PyTorch and Hugging Face re-implementation and architectural study of **MARBERT** (*ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*, Abdul-Mageed et al., ACL-IJCNLP 2021) for Arabic sentiment analysis. The project benchmarks MARBERT against a BiLSTM baseline, evaluates systematic architectural improvements across multiple random seeds, and includes a 30-case linguistic Quality Assurance (QA) suite alongside an interactive Gradio demo.

---

## 1. Project Overview & Scope

* **Pre-trained Backbone:** `UBC-NLP/MARBERT` (BERT-base architecture: 12 Transformer encoder layers, 768 hidden dimension, 12 self-attention heads, 3072 feed-forward dimension, ~163M parameters, 100K WordPiece vocabulary pre-trained on 1B Arabic tweets covering Modern Standard Arabic and multiple Arabic dialects).
* **Datasets Evaluated:**
  * **Primary Multi-Class Dataset (`HTL.csv`):** 15,571 deduplicated Arabic hotel reviews (*Large Multi-Domain Resources for Arabic Sentiment Analysis*, ElSahar & El-Beltagy, CICLing 2015) across 3 sentiment classes (`negative`, `neutral`, `positive`), deterministically split **80/10/10** (`12,456` train / `1,557` validation / `1,558` test; class distribution in train: `2,117` negative, `1,720` neutral, `8,619` positive).
  * **Paper Benchmark Dataset (`HARD`):** 103,995 deduplicated binary hotel reviews (*Hotel Arabic-Reviews Dataset*), split **80/10/10** (`83,196` train / `10,399` validation / `10,400` test) to validate reproduction parity against the original paper's reported results.
* **Experimental Rigor:**
  * Strict data leakage prevention: deduplication prior to stratified splitting (`seed=42`), validation-only model selection (`F1-PN`), and single-pass evaluation on the held-out test set.
  * Multi-seed statistical reporting (`mean ± std` across seeds `1, 2, 3`) for the baseline paper recipe versus the top-performing architectural variant.

---

## 2. Model Architecture & Data Flow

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
│ • Dynamic batch padding (up to max_len = 256 tokens)        │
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
│ • Baseline: Pooled [CLS] token (cls_pooler)                 │
│ • Improved: Attention-masked Mean Pooling over all tokens   │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ Classification Head                                         │
│ • Dropout (p = 0.1) ──► Linear Projection (768 ──► 3)       │
└─────────────────────────────────────────────────────────────┘
```

### Baseline Comparison (`BiLSTM`)
To establish a non-Transformer reference on the exact same stratified split (`src/run_baseline.py`), we trained a bidirectional recurrent neural network:
* **Architecture:** Embedding Layer (`300d`) -> Spatial Dropout -> Bidirectional LSTM (`hidden_size=128` per direction, `256` concatenated) -> Global Max/Mean Pooling -> Linear Classifier (`256 -> 3`).

---

## 3. Architectural Ablations & Improvements

Because MARBERT was pre-trained exclusively with Masked Language Modeling (MLM) and **without** Next Sentence Prediction (NSP), its `[CLS]` pooler projection layer is randomly initialized during fine-tuning. We systematically tested four incremental modifications (`configs/v1_*.yaml` – `v4_*.yaml`):

| Variant | Configuration Changes | Technical Hypothesis |
| :--- | :--- | :--- |
| **`paper`** | `cls_pooler`, Adam (`lr=2e-6`), constant LR, `25` epochs | Reproduces the exact hyperparameter recipe from Abdul-Mageed et al. (2021). |
| **`v1_mean_pool`** | Replaces `cls_pooler` with `mean` token pooling | Averages contextualized representations across all non-padding tokens, bypassing the untrained NSP pooler. |
| **`v2_lr_schedule`** | AdamW (`lr=2e-5`), weight decay `0.01`, `10%` linear warmup + decay, `5` epochs | Accelerates convergence and stabilizes early transformer attention updates compared to constant `2e-6`. |
| **`v3_combined`** | Combines `v1_mean_pool` + `v2_lr_schedule` | Captures both full-sequence contextual pooling and modern AdamW scheduling. |
| **`v4_extras`** | `v3_combined` + Layer-Wise Learning Rate Decay (`0.9`) + Label Smoothing (`0.1`) | Preserves general Arabic representations in lower encoder layers while reducing overconfidence on noisy labels. |

**Two-Stage Evaluation Protocol (`scripts/run_bonus.sh`):**
1. **Stage 1 (Validation Screening):** All variants are trained with `seed=42` and evaluated strictly on the validation set (`--no-test`). `src/select_variant.py` selects the winning architecture by validation **F1-PN**.
2. **Stage 2 (Multi-Seed Benchmarking):** The original `paper` recipe and the winning variant are each trained across 3 independent seeds (`1, 2, 3`), evaluated once on the held-out test set, and aggregated into `results/processed/summary.md`.

---

## 4. Implementation Details & Paper Alignment

| Aspect | Paper Specification (ACL-IJCNLP 2021) | Implementation Details |
| :--- | :--- | :--- |
| **Text Normalization** | Light cleaning: strip diacritics; replace URLs/mentions/hashtags with `URL`/`USER`/`HASHTAG` | `src/preprocess.py` |
| **Optimization** | Adam (`lr=2e-6`), batch size `32`, `max_len=256`, `25` epochs | `configs/paper.yaml` |
| **Checkpoint Selection** | Best epoch selected on validation split using **F1-PN** (macro-F1 of `positive` & `negative`) | `src/engine.py` (`fit()`) — avoids test-set leakage |
| **Precision & Padding** | Full precision TensorFlow implementation | PyTorch + Hugging Face with GPU mixed precision (`fp16`) and dynamic batch padding |
| **Evaluation Suite** | **F1-PN** and Accuracy | `src/evaluation.py`: F1-PN, Accuracy, Macro-F1, Per-Class P/R/F1, and Confusion Matrix |

---

## 5. Repository Structure

```text
marbert-sentiment/
├── app/
│   └── demo.py                 # Gradio web interface for real-time Arabic sentiment prediction
├── configs/
│   ├── paper.yaml              # Original MARBERT fine-tuning recipe
│   ├── v1_mean_pool.yaml       # Ablation 1: Mean token pooling
│   ├── v2_lr_schedule.yaml     # Ablation 2: AdamW (lr=2e-5) + linear warmup/decay
│   ├── v3_combined.yaml        # Ablation 3: Mean pooling + LR schedule
│   ├── v4_extras.yaml          # Ablation 4: Combined + LLRD (0.9) + Label Smoothing (0.1)
│   └── baseline_bilstm.yaml    # BiLSTM baseline hyperparameters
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
│   ├── models.py               # MarbertClassifier & BiLSTM model definitions
│   ├── engine.py               # GPU fp16 training loop, validation tracking & single-pass testing
│   ├── evaluation.py           # Metric computation & confusion matrix visualization
│   ├── run_experiment.py       # CLI entry point for MARBERT experiments (supports --set overrides)
│   ├── run_baseline.py         # CLI entry point for BiLSTM baseline
│   ├── select_variant.py       # Automated validation-based model selection
│   ├── summarize.py            # Multi-seed mean ± std report generator
│   └── utils.py                # Deterministic seeding & YAML config loading
├── testing/                    # 30-case linguistic QA test suite & structured error analysis
├── README.md
└── requirements.txt
```

---

## 6. Installation & Quickstart

### 1. Environment Setup
```bash
git clone [https://github.com/MinaGGGG/marbert-sentiment.git](https://github.com/MinaGGGG/marbert-sentiment.git)
cd marbert-sentiment
pip install -r requirements.txt
```

### 2. Data Preparation
```bash
git clone [https://github.com/hadyelsahar/large-arabic-sentiment-analysis-resouces](https://github.com/hadyelsahar/large-arabic-sentiment-analysis-resouces) data/raw/elsahar
python -m src.prepare_data \
    --input data/raw/elsahar/datasets/HTL.csv \
    --text-col text \
    --label-col polarity \
    --label-map "1:positive,0:neutral,-1:negative" \
    --out-dir data/processed
```
Split statistics and label distributions are saved automatically to `data/processed/stats.json`.

### 3. Training & Evaluation Commands
```bash
# Train MARBERT with the paper's recipe
python -m src.run_experiment --config configs/paper.yaml --seed 42 --save-model

# Train the BiLSTM baseline on the identical split
python -m src.run_baseline --config configs/baseline_bilstm.yaml --seed 42

# Execute Stage 1 ablation screening + Stage 2 multi-seed benchmarking
bash scripts/run_bonus.sh

# Generate aggregated multi-seed summary tables
python -m src.summarize --experiments paper v4_extras baseline_bilstm --seeds 1 2 3 --paper-dataset HARD
```

Every run exports structured artifacts to `results/<dataset>/<config>/seed_<seed>/`:
* `history.csv` & `curves.png` (epoch-by-epoch training/validation loss and F1-PN curves)
* `run_summary.json` (best validation epoch, hyperparameters, and final test scores)
* `test_confusion_matrix.{csv,png}`, `test_per_class_report.csv`, and `test_predictions.csv`

---

## 7. Interactive Gradio Demo & Linguistic QA Suite

### Launching the Web Demo
```bash
python -m app.demo --model-dir results/processed/v4_extras/seed_1/model
```
*(Pass `--share` in cloud environments such as Colab or Kaggle to generate a public link.)*

### Quality Assurance & Error Analysis (`testing/`)
Beyond aggregate test metrics, the model was audited against a **30-scenario linguistic test suite** (`testing/`) covering:
* **Dialectal Generalization:** Modern Standard Arabic (MSA), Egyptian, Gulf, Levantine, and out-of-domain Maghrebi reviews.
* **Complex Linguistic Phenomena:** Double negation, exclusive negation (`مفيش ... غير`), mixed-polarity contrastive clauses (`لكن`, `رغم`), and sarcastic praise.
* **Robustness & Edge Cases:** Purely factual/neutral statements, emoji-only inputs, Arabic–English code-switching, and out-of-distribution (OOD) gibberish/symbols.

---

## 8. References

1. Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (ACL-IJCNLP 2021).
2. ElSahar, H., & El-Beltagy, S. R. (2015). *Building Large Arabic Multi-Domain Resources for Sentiment Analysis*. International Conference on Intelligent Text Processing and Computational Linguistics (CICLing 2015).
3. Elnagar, A., Khalifa, Y. S., & Elnagar, A. (2018). *Hotel Arabic-Reviews Dataset Construction for Sentiment Analysis Applications*. Intelligent Natural Language Processing: Trends and Applications (HARD).