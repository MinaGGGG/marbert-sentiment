# Arabic Sentiment Analysis with MARBERT

An end-to-end PyTorch and Hugging Face re-implementation and architectural study of **MARBERT** (*ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*, Abdul-Mageed et al., ACL-IJCNLP 2021) for Arabic sentiment analysis. The project benchmarks MARBERT against a BiLSTM baseline, evaluates systematic architectural improvements across multiple random seeds, and includes a 30-case linguistic Quality Assurance (QA) suite alongside an interactive Gradio demo[cite: 2, 6].

---

## 1. Project Overview & Scope

* **Pre-trained Backbone:** `UBC-NLP/MARBERT` (BERT-base architecture: 12 Transformer encoder layers, 768 hidden dimension, 12 self-attention heads, 3072 feed-forward dimension, ~163M parameters, 100K WordPiece vocabulary pre-trained on 1B Arabic tweets covering Modern Standard Arabic and multiple Arabic dialects)[cite: 2, 5].
* **Primary Dataset (`HTL.csv`):** 15,571 deduplicated Arabic hotel reviews (*Large Multi-Domain Resources for Arabic Sentiment Analysis*, ElSahar & El-Beltagy, CICLing 2015) across 3 sentiment classes (`negative`, `neutral`, `positive`), deterministically split **80/10/10** (`12,456` train / `1,557` validation / `1,558` test; class distribution in train: `2,117` negative, `1,720` neutral, `8,619` positive)[cite: 2, 5].
* **Cross-Dataset Reference (`HARD`):** Results from the original paper on the binary *Hotel Arabic-Reviews Dataset* (`96.17%` accuracy) are included in `results/processed/summary.md` strictly as an external cross-dataset reference, as our evaluation focuses on the 3-class `HTL` dataset[cite: 3, 5, 4].
* **Experimental Rigor:**
  * Strict data leakage prevention: deduplication prior to stratified splitting (`seed=42`), validation-only model selection (`F1-PN`), and single-pass evaluation on the held-out test set[cite: 3, 5].
  * Multi-seed statistical reporting (`mean ± std` across seeds `1, 2, 3`) for the baseline paper recipe versus the top-performing architectural variant[cite: 3].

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
│ • Dynamic batch padding (max_len = 128 tokens)              │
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
* **Architecture:** Embedding Layer (`128d`) -> 1-layer Bidirectional LSTM (`hidden_size=128` per direction, `256` concatenated) -> Last Forward/Backward Hidden-State Concatenation -> Dropout (`p = 0.3`) -> Linear Classifier (`256 -> 3`)[cite: 3, 7].
* **Training Settings:** Multi-seed evaluation runs (`seeds 1, 2, 3`) were trained with `batch_size=4` and `max_len=128` to match the Transformer input pipeline (while the initial `seed=42` baseline run used the default `configs/baseline_bilstm.yaml` values of `batch_size=64, max_len=256`)[cite: 4, 7].

---

## 3. Architectural Ablations & Improvements

Because MARBERT was pre-trained exclusively with Masked Language Modeling (MLM) and **without** Next Sentence Prediction (NSP), its `[CLS]` pooler projection layer is randomly initialized during fine-tuning[cite: 2]. We systematically evaluated four incremental modifications (`configs/v1_*.yaml` – `v4_*.yaml`):

| Variant | Configuration Changes | Technical Hypothesis |
| :--- | :--- | :--- |
| **`paper`** | `cls_pooler`, Adam (`lr=2e-6`), constant LR, `25` epochs | Reproduces the architecture and optimizer recipe from Abdul-Mageed et al. (2021)[cite: 4]. |
| **`v1_mean_pool`** | Replaces `cls_pooler` with `mean` token pooling | Averages contextualized representations across all non-padding tokens, bypassing the untrained NSP pooler[cite: 2]. |
| **`v2_lr_schedule`** | AdamW (`lr=2e-5`), weight decay `0.01`, `10%` linear warmup + decay, `5` epochs | Accelerates convergence and stabilizes early transformer attention updates compared to constant `2e-6`[cite: 2]. |
| **`v3_combined`** | Combines `v1_mean_pool` + `v2_lr_schedule` | Captures both full-sequence contextual pooling and modern AdamW scheduling[cite: 2]. |
| **`v4_extras`** | `v3_combined` + Layer-Wise Learning Rate Decay (`0.9`) + Label Smoothing (`0.1`) | Preserves general Arabic representations in lower encoder layers while reducing overconfidence on noisy labels[cite: 2]. |

**Two-Stage Evaluation Protocol (`scripts/run_bonus.sh`):**
1. **Stage 1 (Validation Screening):** All variants are trained with `seed=42` and evaluated strictly on the validation set (`--no-test`)[cite: 3, 5]. `src/select_variant.py` selects `v4_extras` as the top variant by validation **F1-PN** (`0.8896` vs. `0.8857`, `0.8830`, `0.8798`)[cite: 5].
2. **Stage 2 (Multi-Seed Benchmarking):** The `paper` recipe and `v4_extras` are each trained across 3 independent seeds (`1, 2, 3`), evaluated once on the held-out test set, and aggregated into `results/processed/summary.md`[cite: 3, 5]. Across the 3 seeds, `v4_extras` achieves a marginal improvement of `+0.30%` Accuracy (`86.33 ± 0.59%` vs. `86.03 ± 0.62%`) and `+0.25%` F1-PN (`88.81 ± 0.69%` vs. `88.56 ± 0.62%`) over the paper recipe, remaining within one standard deviation while converging in 5 epochs instead of 25[cite: 3, 4].

---

## 4. Paper Alignment & Documented Deviations

While `configs/paper.yaml` preserves the exact reference values from Abdul-Mageed et al. (2021), all executed MARBERT training runs applied explicit CLI overrides (`--set batch_size=4 max_len=128`) as recorded in every run's `config.json`[cite: 4, 7]:

| Hyperparameter / Aspect | Paper Specification (ACL-IJCNLP 2021) | Actual Executed Runs (`config.json`) | Justification for Deviation |
| :--- | :--- | :--- | :--- |
| **Batch Size** | `32` | `4` | Adjusted to fit within free cloud GPU VRAM limits without Out-of-Memory (OOM) errors[cite: 4, 7]. |
| **Max Sequence Length** | `256` | `128` | Hotel reviews in `HTL` are concise; `128` tokens cover the review content while reducing attention memory footprint[cite: 4, 7]. |
| **Training Runtime** | ~2 hours target budget | `2.77 – 2.96` hours per 25-epoch `paper` run | Using `batch_size=4` over 25 full epochs increased gradient update steps per epoch on a free T4 GPU (`v4_extras` runs in ~35 mins due to 5-epoch schedule)[cite: 6, 7]. |
| **Optimizer & LR** | Adam (`lr=2e-6`), constant LR | Adam (`lr=2e-6`), constant LR (`paper`) | Exact match with the paper's fine-tuning recipe[cite: 4]. |
| **Epochs & Selection** | `25` epochs, best on dev | `25` epochs, best on validation **F1-PN** | Exact match; validation-only selection avoids test-set leakage[cite: 4]. |
| **Preprocessing & Head** | Strip diacritics; `URL`/`USER`/`HASHTAG`; `[CLS]` + Dropout `0.1` + Linear | Identical (`src/preprocess.py`, `src/models.py`) | Exact match, implemented in PyTorch + Hugging Face with `fp16` mixed precision and dynamic padding[cite: 2, 4]. |

---

## 5. Repository Structure

```text
marbert-sentiment/
├── app/
│   └── demo.py                 # Gradio web interface for real-time Arabic sentiment prediction
├── configs/
│   ├── paper.yaml              # Reference MARBERT fine-tuning recipe
│   ├── v1_mean_pool.yaml       # Ablation 1: Mean token pooling
│   ├── v2_lr_schedule.yaml     # Ablation 2: AdamW (lr=2e-5) + linear warmup/decay
│   ├── v3_combined.yaml        # Ablation 3: Mean pooling + LR schedule
│   ├── v4_extras.yaml          # Ablation 4: Combined + LLRD (0.9) + Label Smoothing (0.1)
│   └── baseline_bilstm.yaml    # BiLSTM baseline hyperparameters
├── data/
│   └── processed/
│       ├── stats.json          # Verified split counts and class distributions (15,571 reviews)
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
Verified split statistics and class counts are committed in `data/processed/stats.json`[cite: 4].

### 3. Training & Evaluation Commands
```bash
# Train MARBERT with the paper's recipe (executed with batch_size=4, max_len=128)
python -m src.run_experiment --config configs/paper.yaml --seed 1 --set batch_size=4 max_len=128

# Train the BiLSTM baseline on the identical split
python -m src.run_baseline --config configs/baseline_bilstm.yaml --seed 1 --set batch_size=4 max_len=128

# Execute Stage 1 ablation screening + Stage 2 multi-seed benchmarking
EXTRA_SET="batch_size=4 max_len=128" bash scripts/run_bonus.sh

# Generate aggregated multi-seed summary tables
python -m src.summarize --experiments paper v4_extras baseline_bilstm --seeds 1 2 3 --paper-dataset HARD
```

---

## 7. Interactive Gradio Demo & Linguistic QA Suite

### Launching the Web Demo
Because model weight files (~650 MB) are excluded from Git via `.gitignore`, train and save a checkpoint first before launching the demo from a fresh clone[cite: 4]:

```bash
# 1. Train and save the winning v4_extras model weights
python -m src.run_experiment --config configs/v4_extras.yaml --seed 1 --set batch_size=4 max_len=128 --save-model

# 2. Launch the Gradio web interface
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

1. Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (ACL-IJCNLP 2021)[cite: 2].
2. ElSahar, H., & El-Beltagy, S. R. (2015). *Building Large Arabic Multi-Domain Resources for Sentiment Analysis*. International Conference on Intelligent Text Processing and Computational Linguistics (CICLing 2015)[cite: 2].