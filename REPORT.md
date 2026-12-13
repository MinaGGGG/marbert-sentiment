# Deep Learning Project Report: Re-implementing and Improving MARBERT on Arabic Tourism Sentiment Analysis

## 1. The Paper

* **Citation**: Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (ACL-IJCNLP 2021), pages 7088–7105.
* **Task**: Arabic Natural Language Understanding across six task clusters (Sentiment Analysis, Social Meaning, Topic Classification, Dialect Identification, Named Entity Recognition, and Question Answering) under the **ARLUE** benchmark (42 datasets). This project replicates the **Sentiment Analysis (SA)** pipeline.
* **Paper Datasets (SA)**: 17 Modern Standard Arabic (MSA) and Dialectal Arabic (DA) sentiment datasets (e.g., `ArSAS`, `ASTD`, `AraSenTi-Tweet`, `HARD`, `AJGT`, `SemEval-2017`) combined into `ARLUE_Senti` (190.9K train / 6.5K dev / 44.2K test across `{negative, neutral, positive}`).
* **Model**: **MARBERT** (`UBC-NLP/MARBERT`) uses the **BERT-Base** Transformer encoder architecture (12 layers, 768 hidden units, 12 attention heads, 100K WordPiece vocabulary, ~163M parameters). Unlike ARBERT (trained on MSA), MARBERT was pre-trained from scratch without the Next Sentence Prediction (NSP) objective on **1B Arabic tweets** (128GB, 15.6B tokens) with sequence length 128, making it specialized for dialectal and social-media Arabic.
* **Paper Fine-Tuning Settings**: Section 3.4 specifies **Adam** optimizer, **learning rate = `2e-6`**, **batch size = `32`**, **max sequence length = `256`**, trained for **25 epochs** with the best checkpoint chosen on the development split.
* **Paper Results (SA)**:
  * `ARLUE_Senti` (3-class): **93.30%** Accuracy / **94.00%** $F_1^{PN}$
  * `AraSenTi-Tweet` (3-class Saudi tweets): **90.00%** $F_1^{PN}$
  * `ArSAS` (3-class tweets): **93.00%** $F_1^{PN}$
  * `ASTD` (3-class Egyptian tweets): **78.00%** $F_1^{PN}$

---

## 2. The New Dataset (`SAtour`)

* **Source**: *SAtour* — Arabic Short-Text Dataset for Sentiment Analysis of Tourism and Leisure Events (Basabain et al., *Expert Systems*; provided in [datasets/raw/SAtour with zero-shot_Prediction.xlsx](datasets/raw/SAtour%20with%20zero-shot_Prediction.xlsx)). The tweets focus on Saudi tourism and Riyadh Season (*موسم الرياض*), mixing MSA, Gulf/Saudi, and Egyptian dialects.
* **Raw vs. Deduplicated Size**:
  * Raw rows: **2,293** tweets
  * Exact duplicate texts removed before splitting: **10** (0 label conflicts)
  * Final unique samples: **2,283** tweets
* **Classes (3-way sentiment)**:
  * `Negative` (0): **731** (32.0%)
  * `Neutral` (1): **835** (36.6%)
  * `Positive` (2): **717** (31.4%)
* **Stratified 80 / 10 / 10 Split** (matching Section 3.4 of the paper, `seed=42`):
  * **Train**: **1,826** (`Negative`: 585, `Neutral`: 668, `Positive`: 573)
  * **Validation**: **228** (`Negative`: 73, `Neutral`: 83, `Positive`: 72)
  * **Test**: **229** (`Negative`: 73, `Neutral`: 84, `Positive`: 72)
* **Length Statistics**: 1–53 words (median 14.0, mean 17.12, 95th percentile 40.0). Maximum MARBERT WordPiece length across train/val is **65 tokens**.

---

## 3. Preprocessing Steps

Implemented reproducibly in [src/prepare_data.py](src/prepare_data.py) and [src/utils.py](src/utils.py):
1. **Column isolation**: Kept only `text` and `sentiment`; excluded `zeroshotlabelling` and `zero-shot labelling score` from model inputs (only evaluated `zeroshotlabelling` on the test split as an external zero-shot reference: 47.60% Accuracy / 57.50% $F_1^{PN}$).
2. **Leakage prevention**: Stripped whitespace and deduplicated identical texts **before** performing the stratified 80/10/10 split.
3. **Light Arabic preprocessing (Paper Section 3.1.2)**: Removed Arabic diacritics (`[\u064B-\u065F\u0670\u06D6-\u06ED]`), replaced any URLs, `@mentions`, and `#hashtags` with `URL`, `USER`, and `HASHTAG`, and collapsed extra whitespace. (Inspection confirmed the SAtour file was already clean of URLs, mentions, hashtags, Latin text, and diacritics.)
4. **Tokenization**:
   * **Baseline LSTM**: Word-level whitespace vocabulary built strictly on `train.csv` (`min_freq=2`, vocab size = **3,425**, `max_len=128`).
   * **MARBERT models**: `UBC-NLP/MARBERT` 100K WordPiece tokenizer (`max_length=256` for faithful paper reproduction; `max_length=128` for Improved MARBERT since max observed length is 65 tokens).

---

## 4. Models & Hyperparameters

### Architecture Block Diagrams

```mermaid
flowchart LR
    subgraph Baseline["Baseline: 1-Layer LSTM (570,883 params)"]
        B1["Input Word IDs (B, L)"] --> B2["Embedding (3425 -> 128)"]
        B2 --> B3["Dropout (0.3)"]
        B3 --> B4["1-Layer LSTM (hidden=128)"]
        B4 --> B5["Last Hidden State (B, 128)"]
        B5 --> B6["Dropout (0.3) -> Linear (128 -> 3)"]
    end
```

```mermaid
flowchart LR
    subgraph Paper["Paper MARBERT (162,843,651 params)"]
        P1["WordPiece IDs (B, 256)"] --> P2["MARBERT Encoder (12L, 768H, 12A)"]
        P2 --> P3["[CLS] Pooler Output (B, 768)"]
        P3 --> P4["Dropout (0.1)"]
        P4 --> P5["Linear (768 -> 3)"]
    end
```

```mermaid
flowchart LR
    subgraph Improved["Bonus Improved MARBERT (164,947,715 params)"]
        I1["WordPiece IDs (B, 128)"] --> I2["MARBERT Encoder (12L, 768H, 12A)"]
        I2 --> I3["Last Hidden States (B, 128, 768)"]
        I3 --> I4["1-Layer BiLSTM (hidden=256/dir -> 512)"]
        I4 --> I5["Masked MeanPool + MaxPool (B, 1024)"]
        I5 --> I6["LayerNorm (1024)"]
        I6 --> I7["5x Multi-Sample Dropout (0.3) -> Linear (1024 -> 3)"]
    end
```

### Hyperparameter Comparison

| Setting | Paper (MARBERT) | Our Paper Reproduction | Course Baseline (LSTM) | Bonus Improved MARBERT |
|---|---|---|---|---|
| Backbone / Architecture | BERT-Base (`MARBERT`) | `UBC-NLP/MARBERT` + `[CLS]` Linear | 1-Layer LSTM (`128d`) | `UBC-NLP/MARBERT` + BiLSTM + Mean/Max + 5x MSD |
| Parameters | ~163M | 162,843,651 | 570,883 | 164,947,715 |
| Max Sequence Length | 256 | 256 | 128 | 128 |
| Batch Size | 32 | 32 | 32 | 32 |
| Optimizer | Adam | Adam | Adam | AdamW (`weight_decay=0.01`) |
| Learning Rate | `2e-6` | `2e-6` | `1e-3` | `2e-5` (head `4e-5`) + LLRD (`0.95`) |
| LR Schedule | Constant | Constant | Constant | Cosine decay + 10% linear warmup |
| Regularization | Dropout `0.1` | Dropout `0.1` | Dropout `0.3`, grad clip `1.0` | Label smoothing `0.05`, 5x MSD `0.3`, grad clip `1.0` |
| Epochs | 25 | 25 | 25 | 15 |

---

## 5. Test Results & Training Curves

All models were trained on the identical 1,826-sample training split, checkpoint-selected strictly on the 228-sample validation split, and evaluated on the 229-sample test split.

### Unified Results Table

| Model / Benchmark | Dataset | Accuracy | $F_1^{PN}$ (Paper) | Macro F1 | Neg F1 | Neut F1 | Pos F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Paper SOTA: `ARLUE_Senti` | ARLUE (17 datasets) | 93.30% | 94.00% | — | — | — | — |
| Paper SOTA: `AraSenTi-Tweet` | Saudi Tweets | — | 90.00% | — | — | — | — |
| Pre-existing Zero-Shot Column | SAtour (Test) | 47.60% | 57.50% | 44.34% | — | — | — |
| **Baseline: 1-Layer LSTM** (`seed=42`) | SAtour (Test) | 59.83% | 61.33% | 59.88% | 60.00% | 56.96% | 62.67% |
| **Paper MARBERT** (`seed=42`) | SAtour (Test) | 74.67% | 78.43% | 74.66% | 81.05% | 67.11% | 75.82% |
| **Paper MARBERT (3-seed mean ± std)** | SAtour (Test) | 77.00 ± 1.79% | 79.50 ± 0.89% | 77.08 ± 1.85% | 81.78 ± 0.67% | 72.26 ± 3.81% | 77.21 ± 1.12% |
| **Bonus Improved MARBERT** (`seed=42`) | SAtour (Test) | 79.48% | 80.98% | 79.63% | 83.33% | 76.92% | 78.62% |
| **Bonus Improved MARBERT (3-seed mean ± std)** | SAtour (Test) | **79.48 ± 0.36%** | **81.58 ± 0.43%** | **79.60 ± 0.42%** | **83.52 ± 0.14%** | **75.65 ± 1.50%** | **79.63 ± 0.73%** |

### Confusion Matrices & Training Notes

* Full per-epoch training/validation histories and 3×3 confusion matrices for all runs are saved in `results/runs/` and `results/summary_report.json` (and can be plotted anytime via `python -m src.evaluate_all`).
  * **Baseline LSTM (`seed=42`)**: `[[45, 15, 13], [21, 45, 18], [11, 14, 47]]`
  * **Paper MARBERT (`seed=42`)**: `[[62, 6, 5], [15, 51, 18], [3, 11, 58]]`
  * **Improved MARBERT (`seed=42`)**: `[[60, 8, 5], [8, 65, 11], [3, 12, 57]]`

---

## 6. Discussion: Why Results Differ from the Paper

1. **Large Margin Over the Course Baseline**: MARBERT improves over the scratch 1-layer LSTM by **+17.17% Accuracy** and **+18.17% $F_1^{PN}$** (3-seed mean). A word-level LSTM trained from scratch on only 1,826 tweets suffers from out-of-vocabulary dialectal words and sparse morphology, whereas MARBERT brings rich contextual Arabic dialect representations from 1B tweets.
2. **Why SAtour Scores (~77–80%) Are Lower Than `ARLUE_Senti` (93.3%) and `AraSenTi-Tweet` (90.0%)**:
   * **Dataset scale**: `SAtour` has only **1,826** training samples compared to **11.1K** in `AraSenTi-Tweet` and **190.9K** in `ARLUE_Senti`.
   * **Neutral class ambiguity**: In tourism/event tweets (e.g., announcements or subtle sarcasm about Riyadh Season), `Neutral` is consistently the hardest class (`72.26%` F1 vs. `81.78%` Negative F1 in Paper MARBERT), lowering overall accuracy and macro F1 relative to binary or clearer sentiment benchmarks.
   * **Optimization mismatch on small data**: The paper's 25-epoch constant-LR Adam (`lr=2e-6`, `weight_decay=0.0`) drove training loss down to `~0.02` while pushing validation loss up to `0.85–0.97` (overconfident logits), creating noticeable seed-to-seed variance (`±1.85%` Macro F1) and a validation-to-test generalization gap (`84.20%` val Macro F1 vs. `77.08%` test Macro F1).

---

## 7. Bonus: Model Improvement & Gradio Demo App

### Bonus A: Validation-Driven Model Improvement

All candidate modifications were tested **strictly on the validation set** (`--skip-test`, `seed=42`) before touching the test set:

| Candidate (Validation Only, `seed=42`) | Best Epoch | Val Loss | Val Accuracy | Val $F_1^{PN}$ | Val Macro F1 |
|---|---:|---:|---:|---:|---:|
| Paper MARBERT (`[CLS]`, `lr=2e-6`, Adam) | 24 | 0.9326 | 83.77% | 85.90% | 83.85% |
| `layer_pool_msd` (Top-4 layers + CLS/Mean/Max + 5x MSD, `lr=1e-5`) | 6 | **0.4057** | 87.28% | **89.34%** | 87.44% |
| `layer_pool_msd` (`lr=2e-5`) | 5 | 0.4606 | 85.53% | 87.46% | 85.56% |
| **`bilstm_msd` (MARBERT + BiLSTM + Mean/Max + 5x MSD, `lr=2e-5`)** | 11 | 0.4631 | **87.72%** | 89.08% | **87.78%** |

**What changed and why it helped**:
1. **Sequential BiLSTM + Masked Mean & Max Pooling Head**: Instead of relying solely on BERT's `[CLS]` `pooler_output`, passing MARBERT's contextual token sequence through a 1-layer BiLSTM (`hidden=256` per direction) and concatenating Mean + Max pooling captures both overall sentence tone and sharp localized sentiment phrases in dialectal tweets.
2. **5-Branch Multi-Sample Dropout (`p=0.3`) + Label Smoothing (`0.05`)**: Averaging 5 dropout masks and smoothing targets prevented the logit overconfidence seen in the paper setup (`val_loss` dropped from `0.93` to `0.46–0.49`).
3. **AdamW + Cosine Warmup + Layer-Wise Learning Rate Decay (`0.95`)**: Higher learning rate on the new classification head (`4e-5`) with gentler updates on lower Transformer layers (`lr * 0.95^d`) stabilized fine-tuning on 1,826 tweets.

**3-Seed Bonus Outcome (`seeds = 42, 123, 2024`)**:
* **Test Accuracy**: `77.00 ± 1.79%` $\rightarrow$ **`79.48 ± 0.36%`** (**+2.48%**, ~5x lower std)
* **Test $F_1^{PN}$ (Paper Metric)**: `79.50 ± 0.89%` $\rightarrow$ **`81.58 ± 0.43%`** (**+2.08%**)
* **Test Macro F1**: `77.08 ± 1.85%` $\rightarrow$ **`79.60 ± 0.42%`** (**+2.52%**, ~4.4x lower std)
* The largest per-class gain came on the hardest **`Neutral`** class (`72.26%` $\rightarrow$ **`75.65%`** F1).

### Bonus B: Interactive Gradio Demo App

Implemented in [app.py](app.py) (`python app.py` on port `7860`). Users can enter any Arabic tweet/review (or click Riyadh Season examples) to view the Section 3.1.2 preprocessed text and side-by-side class probabilities from **Baseline 1-Layer LSTM**, **Paper MARBERT**, and **Improved MARBERT**.

---

## 8. Team Member Contributions

*(Fill in each group member's name and specific GitHub commits/tasks before final submission.)*
* **Member 1**: Dataset preparation, exploratory analysis, baseline LSTM, ...
* **Member 2**: MARBERT paper reproduction, evaluation metrics & plotting, ...
* **Member 3**: Bonus architecture improvements, 3-seed experiments, Gradio demo app, report & presentation, ...
