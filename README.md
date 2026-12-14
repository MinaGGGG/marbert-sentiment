# Arabic Sentiment Analysis with MARBERT on SAtour

Fine-tuning [`UBC-NLP/MARBERT`](https://huggingface.co/UBC-NLP/MARBERT) (Abdul-Mageed et al., ACL-IJCNLP 2021) for 3-class Arabic tweet sentiment classification (`Negative`, `Neutral`, `Positive`) on the SAtour Riyadh Season dataset, compared against a 1-layer LSTM baseline and an improved MARBERT variant on the exact same stratified train/validation/test split.

- **Dataset file in repository:** `data/tweets.xlsx`
- **Dataset source:** [SAtour-A-dataset-with-Zero-shot-automatic-labelling-for-Arabic-short-text-Sentiment-Analysis](https://github.com/sbasabain/SAtour-A-dataset-with-Zero-shot-automatic-labelling-for-Arabic-short-text-Sentiment-Analysis) (the source repository has no README, so how the ground-truth `sentiment` labels were created is not assumed).
- **Dataset size:** 2,293 raw rows → 10 exact duplicate texts removed (0 label conflicts) → **2,283 unique tweets** (`Negative`: 731, `Neutral`: 835, `Positive`: 717), split once (seed 42) into **1,598 train / 342 validation / 343 test**.

---

## Project Structure

```text
README.md  requirements.txt  .gitignore
data/      tweets.xlsx  train.csv  val.csv  test.csv
src/       settings.py  preprocess.py  split_data.py  metrics.py
           train_marbert.py  train_lstm.py  evaluate.py  plot_results.py  app.py
results/   metrics/  figures/
docs/      report.docx  presentation.pptx  study_guide.md
tools/     make_report.py  make_slides.py
```

---

## Setup & Commands (`uv`)

Run all commands from the project root in order:

```bash
# 1. Create virtual environment and install dependencies
uv venv .venv
uv pip install -r requirements.txt

# 2. Deduplicate, run paper preprocessing check, and create stratified 70/15/15 splits
uv run --no-project python -m src.split_data

# 3. Train 1-layer LSTM baseline (Run C, seeds 42, 43, 44)
uv run --no-project python -m src.train_lstm --seed 42
uv run --no-project python -m src.train_lstm --seed 43
uv run --no-project python -m src.train_lstm --seed 44

# 4. Train Original MARBERT (Run A, seeds 42, 43, 44)
uv run --no-project python -m src.train_marbert --seed 42
uv run --no-project python -m src.train_marbert --seed 43
uv run --no-project python -m src.train_marbert --seed 44

# 5. Train Improved MARBERT (Run B: R-Drop alpha=0.5 + Label Smoothing eps=0.1, seeds 42, 43, 44)
uv run --no-project python -m src.train_marbert --improved --seed 42
uv run --no-project python -m src.train_marbert --improved --seed 43
uv run --no-project python -m src.train_marbert --improved --seed 44

# 6. One-time test evaluation & figures
uv run --no-project python -m src.evaluate
uv run --no-project python -m src.plot_results

# 7. Gradio demo app
uv run --no-project python -m src.app

# 8. (Optional) Rebuild report.docx and presentation.pptx from saved metrics
uv run --no-project python tools/make_report.py
uv run --no-project python tools/make_slides.py
```

---

## Deliverables

- **Report:** `docs/report.docx` (built by `tools/make_report.py` from `results/metrics/` and `results/figures/`)
- **Slides:** `docs/presentation.pptx` (11 slides with speaker notes, built by `tools/make_slides.py`)
- **Study Guide:** `docs/study_guide.md` (file walkthrough, tensor shapes, concepts, 24 instructor Q&As)
- **Live Demo:** `src/app.py` (Gradio app comparing LSTM Baseline, Original MARBERT, and Improved MARBERT side by side with paper preprocessing)

---

## Settings Comparison Table

| Setting | Paper (Abdul-Mageed et al., 2021) | Original MARBERT (Mine) | Improved MARBERT | Reason | Effect on Results |
|---|---|---|---|---|---|
| Framework | TensorFlow (pre-training & original repo) | PyTorch (`transformers` model + plain loop) | PyTorch (`transformers` model + plain loop) | Course stack and readable training loop | Equivalent math/architecture |
| Classification head | Not specified in §3.4 | HF default (`BertPooler` + `Dropout(0.1)` + `Linear(768, 3)`) | HF default (`BertPooler` + `Dropout(0.1)` + `Linear(768, 3)`) | Paper leaves head unspecified; standard BERT head | Same parameter count (162,843,651) |
| Sequence length & padding | Max length 256 | Truncate at 256; pad each batch to batch max | Truncate at 256; pad each batch to batch max | Longest tweet is 53 words; dynamic padding saves laptop VRAM | Faster runs, no truncation loss |
| Dataset split | 80% / 10% / 10% (when no source split) | Stratified 70% / 15% / 15% (1,598 / 342 / 343) | Stratified 70% / 15% / 15% (same CSVs) | Larger val/test sets (~342 tweets) for stabler evaluation | Shared fixed benchmark across all runs |
| Batch size & precision | Batch size 32 | Batch size 32, FP32 (`grad_accum=1`) | Batch size 32, FP32 (`grad_accum=1`) | Fits in 3.13 GB of 8 GB RTX 3080 VRAM | Exact paper batch size preserved |
| Optimizer & LR | Adam, `lr = 2e-6`, 25 epochs | Adam, `lr = 2e-6`, 25 epochs | Adam, `lr = 2e-6`, 25 epochs | Matches paper §3.4 (tested `5e-6` on val; hurt F1-PN) | No LR change needed |
| Training objective | Standard cross-entropy loss | Standard cross-entropy loss | **R-Drop** ($\alpha=0.5$) + **Label Smoothing** ($\varepsilon=0.1$) | Addresses overfitting, overconfidence, and seed instability on 1,598 tweets | Val F1-PN `+0.0060` (`0.8490` vs `0.8430`); Test F1-PN `0.8209±0.0117` vs `0.8138±0.0060` (within seed std); Test loss `0.7370 -> 0.5697`; `>0.9` errors halved (`42.7 -> 21.0`) |

---

## Improved model

### 1. Why we considered these candidates (and why the others were rejected)

Instead of guessing random tricks, we started from the dataset and Original MARBERT's Stage 3 validation evidence:

- **What we ruled out immediately:**
  - *Extra Arabic preprocessing:* SAtour tweets are already normalized (`0` URLs, mentions, hashtags, diacritics, hamza-on-alef, or taa marbuta), so extra cleaning rules cannot add signal.
  - *Class weighting:* The three classes are nearly balanced (`32.0%` Negative, `36.6%` Neutral, `31.4%` Positive), so class imbalance is not the bottleneck.
  - *Data augmentation, ensembles, or switching to MARBERT-v2:* Either noisy on dialectal Arabic, adds complexity, or breaks the rule of making one focused change to MARBERT.
- **What the Stage 3 validation evidence and MARBERT's design pointed to:**
  - *Severe overfitting & overconfidence:* `train_loss` drops to `0.03` while `val_loss` climbs from `0.52` (epoch 4–5) to `0.85` (epoch 25), and ~70% of validation errors have probability `> 0.90`. That pointed directly to **regularization / calibration** (**R-Drop** and **Label Smoothing**).
  - *Unstable `Neutral` boundary:* 92% of validation errors lie across the `Neutral` boundary and seeds disagree on `42 / 342` (`12.3%`) validation tweets—pointing to **R-Drop**, which penalizes prediction flips under internal perturbations.
  - *No NSP pre-training (§3.2.2):* MARBERT was pre-trained without Next Sentence Prediction, so `[CLS]` was not trained as a sentence-level summary—making **Masked Mean Pooling** the natural architectural candidate.

The three candidate changes we evaluated:

1. **Masked Mean Pooling (replacing `[CLS]` + `BertPooler`):**
   MARBERT was pre-trained without the Next Sentence Prediction (NSP) objective, so its `[CLS]` token and `BertPooler` were not trained for sentence-level classification during pre-training. Averaging all non-padding token representations can sometimes help on long documents, **but we rejected it** because SAtour tweets are very short (median 14 words, max 53), where 12 bidirectional self-attention layers already aggregate the whole tweet into `[CLS]` within a few epochs. Replacing the pooling head also modifies the model architecture and does not directly fix the severe post-epoch-5 overfitting and overconfidence observed in Original MARBERT.
2. **Label Smoothing Cross-Entropy:**
   Replacing hard one-hot targets `[0, 0, 1]` with smoothed targets `[ε/3, ε/3, 1 - 2ε/3]` stops logits from growing infinitely large. **We rejected it** because it penalizes all non-target classes equally (treating a rare `Negative ↔ Positive` flip the same as a frequent `Neutral ↔ Positive` boundary error) and mainly improves probability calibration (`val_loss`) without directly stabilizing class boundaries across seeds.
3. **R-Drop — Regularized Dropout (Liang et al., NeurIPS 2021) [CHOSEN]:**
   Enforces prediction consistency across two random dropout forward passes of the same tweet during training, directly targeting overfitting, overconfident errors, and seed-to-seed boundary instability without adding parameters or changing inference.

### 2. Chosen main change and the weakness it addresses

- **One-sentence summary:** *During training, pass each batch through MARBERT twice with different random dropout masks and add a symmetric KL-divergence penalty between the two predicted probability distributions.*
- **Specific weakness in this setup and dataset:**
  On SAtour's small, already-normalized training set (`1,598` tweets), Original MARBERT (`162.8M` parameters) memorizes the training tweets rapidly and becomes overconfident around the `Neutral` decision boundary. Our Stage 3 validation measurements show four concrete symptoms:
  1. **Severe overfitting after epoch 5:** `train_loss` drops from `~1.07` to `0.0257–0.0374` by epoch 25, while `val_loss` hits its minimum at epoch 4–5 (`0.5144–0.5253`) and climbs to `0.8252–0.8690`.
  2. **Overconfident mistakes:** At the best validation checkpoints, average predicted probability on **wrong** validation tweets is `0.8965` (seed 42), `0.8442` (seed 43), and `0.9242` (seed 44); `34–49` out of `62–66` errors per seed have confidence `> 0.90`.
  3. **`Neutral` boundary errors dominate:** From the 3-seed mean validation confusion matrix, ~92% of all errors (`~59.3` out of `64.3` errors per seed) happen between `Neutral` and `Positive`/`Negative`, making `Neutral` F1 (`0.7559 ± 0.0170`) much lower than `Negative` (`0.8326 ± 0.0105`) and `Positive` (`0.8533 ± 0.0153`).
  4. **Seed instability:** Seeds 42, 43, and 44 disagree on `42 / 342` (`12.3%`) validation tweets.

### 3. How it works (for a student)

During training, BERT/MARBERT has dropout layers (`p = 0.1`) that randomly zero out 10% of hidden units on each forward pass. Normally, a tweet is passed through the model once per step. With **R-Drop**:

1. We pass the same mini-batch `input_ids` through the model **twice** in `model.train()` mode. Because dropout picks a different random 10% mask each time, we get two slightly different logit vectors $z_1, z_2$ and softmax probability vectors $p_1, p_2$.
2. We compute the normal cross-entropy loss on both passes and average them:
   $$\mathcal{L}_{\text{CE}} = \frac{1}{2}\big(\text{CE}(p_1, y) + \text{CE}(p_2, y)\big)$$
3. We add $\alpha$ times the **symmetric KL divergence** between $p_1$ and $p_2$, which penalizes the model whenever two dropout masks disagree on the same tweet:
   $$\mathcal{L}_{\text{KL}} = \frac{1}{2}\big(\text{KL}(p_1 \| p_2) + \text{KL}(p_2 \| p_1)\big), \qquad \mathcal{L} = \mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}}$$
4. **At validation and test time:** Dropout is turned off (`model.eval()`), and only **one** normal forward pass runs—so the model architecture, parameter count, and inference behavior are unchanged.

**Small numerical example:**
Suppose a tweet's true label is `Positive` (class 2), and with $\alpha = 1.0$:
- Forward pass 1 (mask A) predicts $p_1 = [0.10,\; 0.20,\; 0.70]$
- Forward pass 2 (mask B) predicts $p_2 = [0.15,\; 0.45,\; 0.40]$ (dropout hid a key positive phrase, pushing probability into `Neutral`)

Then:
- $\text{CE}(p_1, y) = -\ln(0.70) = 0.3567$, $\quad \text{CE}(p_2, y) = -\ln(0.40) = 0.9163 \implies \mathcal{L}_{\text{CE}} = 0.6365$
- $\text{KL}(p_1 \| p_2) = 0.10\ln\frac{0.10}{0.15} + 0.20\ln\frac{0.20}{0.45} + 0.70\ln\frac{0.70}{0.40} = 0.1890$
- $\text{KL}(p_2 \| p_1) = 0.15\ln\frac{0.15}{0.10} + 0.45\ln\frac{0.45}{0.20} + 0.40\ln\frac{0.40}{0.70} = 0.2019$
- $\mathcal{L}_{\text{KL}} = \frac{1}{2}(0.1890 + 0.2019) = 0.1954$
- **Total R-Drop loss:** $\mathcal{L} = 0.6365 + 1.0 \times 0.1954 = 0.8319$

That extra `0.1954` penalty forces MARBERT not to rely on a single fragile cue that dropout can mask out, smoothing overconfident predictions near the `Neutral` boundary.

**Code size:** About **14 lines of plain PyTorch** (`F.cross_entropy(..., label_smoothing=...)`, `F.log_softmax`, `F.softmax`, `F.kl_div`) inside `src/train_marbert.py`, controlled by `--improved`.

#### Addition of Label Smoothing (user-approved extension)

When we tested R-Drop alone across 3 seeds, it raised validation `F1-PN` (`0.8430 -> 0.8512`) and reduced seed disagreement (`42 -> 34` tweets), **but** it still left late-epoch `val_loss` high (`0.7907` vs. Original's `0.7040`) and mean confidence on wrong validation predictions high (`0.9402`). By explicit project decision, we paired R-Drop ($\alpha = 0.5$) with **Label Smoothing** ($\varepsilon = 0.1$) inside the cross-entropy term while preserving the R-Drop-only runs (`marbert_rdrop_only`) for ablation.

- **How Label Smoothing works:** Instead of training toward hard one-hot targets `[0, 0, 1]` (which pushes logits toward infinity), it uses soft targets $[\varepsilon/3,\; \varepsilon/3,\; 1 - 2\varepsilon/3]$. For $\varepsilon = 0.1$ on 3 classes, the target becomes `[0.0333, 0.0333, 0.9333]`. This prevents overconfident logits without changing inference.
- **Continuing our numerical example** ($\alpha = 0.5$, $\varepsilon = 0.1$, $p_1 = [0.10, 0.20, 0.70]$, $p_2 = [0.15, 0.45, 0.40]$, true class `Positive`):
  - Smoothed CE1 $= -(0.0333\ln 0.10 + 0.0333\ln 0.20 + 0.9333\ln 0.70) = 0.4633$, smoothed CE2 $= 0.9451 \implies \mathcal{L}_{\text{CE}} = 0.7042$
  - With $\alpha = 0.5$ and $\mathcal{L}_{\text{KL}} = 0.1954$, total loss $= 0.7042 + 0.5 \times 0.1954 = 0.8019$ (matching `F.cross_entropy(..., label_smoothing=0.1)`).

### 4. Expected result and what would prove us wrong

- **Expected result:** Lower `val_loss` (less overfitting after epoch 5 and fewer `>0.90`-confidence errors), higher `Neutral` F1, and 3-seed mean validation `F1-PN` clearly exceeding Original MARBERT's `0.8430 ± 0.0037` by more than seed-to-seed variation (target: `+0.008` to `+0.020` `F1-PN`, with comparable or smaller seed std).
- **What would show we were wrong:** If across all tested $\alpha$ values on validation, R-Drop fails to beat `0.8430` by more than `~0.004` (seed std), or slows optimization down so `train_loss` remains high and validation `F1-PN` drops below Original MARBERT.

### 5. Validation tuning and 3-seed validation results

All tuning was done strictly on `val.csv` (`seed=42`) while `test.csv` remained untouched:

**Step A — R-Drop $\alpha$, dropout, and learning rate sweep (`seed=42`, `val.csv`):**

| Run | $\alpha$ | $\varepsilon$ | Dropout | LR | Best Ep | Val Loss (best ep) | Val Acc | Val F1-PN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tune_rdrop_a05` **(chosen $\alpha$)** | **0.5** | 0.0 | **0.1** | **2e-6** | 22 | 0.7539 | **0.8333** | **0.8599** |
| `tune_rdrop_a10` | 1.0 | 0.0 | 0.1 | 2e-6 | 17 | 0.6671 | 0.8246 | 0.8452 |
| `tune_rdrop_a20` | 2.0 | 0.0 | 0.1 | 2e-6 | 19 | 0.6640 | 0.8187 | 0.8480 |
| `tune_rdrop_d02` | 0.5 | 0.0 | 0.2 | 2e-6 | 25 | 0.7051 | 0.8304 | 0.8551 |
| `tune_rdrop_lr5e6` | 0.5 | 0.0 | 0.1 | 5e-6 | 3 | 0.4863 | 0.8246 | 0.8480 |

Neither `dropout=0.2` nor `lr=5e-6` beat pure R-Drop ($\alpha=0.5$) with paper defaults (`dropout=0.1`, `lr=2e-6`), so paper defaults were kept. (Higher `lr=5e-6` peaked at epoch 3 and overfit rapidly, reaching `val_loss=1.0737` by epoch 23.)

**Step B — Label Smoothing sweep (`seed=42`, R-Drop $\alpha=0.5$, `val.csv`):**

| Run | $\alpha$ | $\varepsilon$ | Best Ep | Val Loss (best ep) | Mean Err Conf | Val Acc | Val F1-PN |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tune_rdrop_ls005` | 0.5 | 0.05 | 20 | 0.6289 | 0.8816 | 0.8216 | 0.8453 |
| `tune_rdrop_ls010` **(chosen $\varepsilon$)** | **0.5** | **0.10** | 17 | 0.5584 | 0.8547 | **0.8246** | **0.8483** |
| `tune_rdrop_ls015` | 0.5 | 0.15 | 15 | 0.5233 | 0.8054 | 0.8246 | 0.8478 |

**Step C — 3-seed validation ablation (`seeds 42, 43, 44`, `val.csv`):**

| Model | Val Acc | Val F1-PN | Val Macro F1 | Neg F1 | Neu F1 | Pos F1 | Best-Ep Val Loss | Err Conf (`>0.9` errs) | Seed Disagreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original MARBERT | 0.8119 ± 0.0061 | 0.8430 ± 0.0037 | 0.8140 ± 0.0059 | 0.8326 ± 0.0105 | 0.7559 ± 0.0170 | 0.8533 ± 0.0153 | 0.7040 ± 0.1193 | 0.8883 (`41.7`) | `42 / 342` |
| R-Drop only ($\alpha=0.5$) | **0.8226 ± 0.0094** | **0.8512 ± 0.0078** | **0.8243 ± 0.0098** | **0.8480 ± 0.0117** | 0.7707 ± 0.0144 | 0.8543 ± 0.0084 | 0.7907 ± 0.0355 | 0.9402 (`49.0`) | **`34 / 342`** |
| **Improved MARBERT (R-Drop $\alpha=0.5$ + LS $\varepsilon=0.1$)** | 0.8216 ± 0.0051 | 0.8490 ± 0.0019 | 0.8239 ± 0.0054 | 0.8373 ± 0.0062 | **0.7738 ± 0.0142** | **0.8607 ± 0.0066** | **0.5451 ± 0.0403** | **0.8119 (`23.0`)** | `36 / 342` |

- **What validation measured:** Adding Label Smoothing ($\varepsilon=0.1$) on top of R-Drop ($\alpha=0.5$) beat Original MARBERT on **every single seed** (`0.8483` vs `0.8387`, `0.8475` vs `0.8448`, `0.8511` vs `0.8454`), cut seed-to-seed `F1-PN` std nearly in half (`0.0037 -> 0.0019`), lifted `Neutral` F1 by **+0.0179**, reduced best-epoch `val_loss` from `0.7040` to **`0.5451`**, and cut `>0.90`-confidence validation errors nearly in half (`41.7 -> 23.0`).

### 6. Test-set results and error analysis (`test.csv`, n = 343, evaluated once)

#### Main Test Results Table (3 seeds mean ± std)

| Model | Test Accuracy | Test F1-PN | Test Macro F1 | Negative F1 | Neutral F1 | Positive F1 | Test Loss | Err Conf (`>0.9` errs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LSTM Baseline** (1 layer) | 0.5219 ± 0.0146 | 0.5122 ± 0.0174 | 0.5205 ± 0.0150 | 0.4840 ± 0.0086 | 0.5370 ± 0.0168 | 0.5404 ± 0.0269 | 2.5621 ± 0.6538 | 0.8897 (`109.0`) |
| **Original MARBERT** | 0.7872 ± 0.0050 | 0.8138 ± 0.0060 | 0.7890 ± 0.0048 | 0.8095 ± 0.0106 | 0.7392 ± 0.0217 | 0.8182 ± 0.0066 | 0.7370 ± 0.1529 | 0.8713 (`42.7`) |
| **Improved MARBERT** (R-Drop + LS) | **0.7940 ± 0.0161** | **0.8209 ± 0.0117** | **0.7964 ± 0.0166** | **0.8167 ± 0.0163** | **0.7475 ± 0.0266** | **0.8251 ± 0.0076** | **0.5697 ± 0.0707** | **0.7819 (`21.0`)** |

- *Extra reference line (NOT our baseline):* Dataset `zeroshotlabelling` predictions on the 343 test tweets give Accuracy `0.4927` (`169/343`), F1-PN `0.5957`, Macro F1 `0.4563`.
- *Ablation (`marbert_rdrop_only`, R-Drop $\alpha=0.5$ without Label Smoothing):* Test Accuracy `0.7901 ± 0.0101`, F1-PN `0.8184 ± 0.0074`, Macro F1 `0.7916 ± 0.0107`, Test Loss `0.8015 ± 0.0324`, Mean Error Conf `0.8952` (`50.0` errors `> 0.90`).

#### Per-seed Test Scores & Per-Class Breakdown

- **Original MARBERT per seed (`F1-PN` / `Acc`):** seed 42 `0.8118 / 0.7930`, seed 43 `0.8206 / 0.7843`, seed 44 `0.8092 / 0.7843`.
- **Improved MARBERT per seed (`F1-PN` / `Acc`):** seed 42 `0.8325 / 0.8105`, seed 43 `0.8210 / 0.7930`, seed 44 `0.8092 / 0.7784`.
- **Per-class Precision / Recall / F1 on test:**
  - `Negative` (n=110): Original `0.8146 / 0.8061 / 0.8095` vs. Improved `0.8197 / 0.8152 / 0.8167`.
  - `Neutral` (n=126): Original `0.7548 / 0.7249 / 0.7392` vs. Improved `0.7463 / 0.7513 / 0.7475`.
  - `Positive` (n=107): Original `0.7966 / 0.8411 / 0.8182` vs. Improved `0.8286 / 0.8224 / 0.8251`.

#### Real Test Tweets Where Original and Improved Disagreed

Probabilities below are 3-seed means `[P(Neg), P(Neu), P(Pos)]`:

**Tweets Improved MARBERT got right (≥2/3 seeds) and Original got wrong (≤1/3 seeds)** (7 total on test):
1. `موسم جده يفششل يازين موسم الرياض بس` (*"Jeddah Season is embarrassing, how nice Riyadh Season is"* — **True: `Negative`**)
   - Original: `Positive` (1/3 seeds right, mean probs `[0.438, 0.011, 0.551]`) | Improved: **`Negative`** (3/3 seeds right, `[0.734, 0.046, 0.219]`)
2. `خلاص جزت وصديت الارتباط شفت الشعب حفلات موضي الشمراني مهوين وفالتين` (*Complaint about wild behavior at concert* — **True: `Negative`**)
   - Original: `Positive` (1/3 seeds right, `[0.324, 0.034, 0.642]`) | Improved: **`Negative`** (3/3 seeds right, `[0.568, 0.119, 0.313]`)
3. `امام للحرم المكي هيئه الترفيه بموسم الرياض خساره دقيقه قضيناها الاستماع له السعوديه تتقدم` (*Criticism of an imam / GEA: "a waste of a minute listening to him"* — **True: `Negative`**)
   - Original: `Positive` (1/3 seeds right, `[0.319, 0.017, 0.665]`) | Improved: **`Negative`** (2/3 seeds right, `[0.560, 0.063, 0.377]`)
4. `قاعد اتكلم طلابي سيتي وك وعن الانيمي ورشا رزق اهخخ خلي شجون تجي وراح اهايط عليهم واقلهم المسرحيه لاتفوتكم` (*Talking to students about City Walk, anime, and Rasha Rizq* — **True: `Neutral`**)
   - Original: `Positive` (0/3 seeds right, `[0.009, 0.291, 0.700]`) | Improved: **`Neutral`** (2/3 seeds right, `[0.034, 0.586, 0.380]`)

**Tweets Original MARBERT got right (≥2/3 seeds) and Improved got wrong (≤1/3 seeds)** (4 total on test):
1. `بكره نولعها بمدل بيست واليوم والي الاحد ان شاء الله راح نحضر حفل مدل بيست اللي بيكون واحد اضخم الحفلات الغنائيه واللي راح يتواجد فيها افضل الفنانين العرب` (*"Tomorrow we light it up at MDLBeast... one of the biggest concerts with the best Arab artists"* — **True: `Positive`**)
   - Original: **`Positive`** (3/3 seeds right, `[0.011, 0.302, 0.687]`) | Improved: `Neutral` (1/3 seeds right, `[0.042, 0.584, 0.375]`)
2. `يا جماعه وش السالفه المشاهير طالعين لندن اليوتيوبر وش السالفه ساحبين ع موسم الرياض` (*"Guys what's going on, celebrities/YouTubers went to London, skipping Riyadh Season"* — **True: `Neutral`**)
   - Original: **`Neutral`** (2/3 seeds right, `[0.387, 0.605, 0.008]`) | Improved: `Negative` (1/3 seeds right, `[0.592, 0.378, 0.030]`)

#### What Was Measured vs. Hypotheses

- **What was measured (facts):**
  1. **MARBERT vs. LSTM Baseline:** Original MARBERT outperformed the 1-layer LSTM by **+0.3016 Test F1-PN** (`0.8138` vs `0.5122`) and **+0.2653 Test Accuracy** (`0.7872` vs `0.5219`).
  2. **Improved vs. Original on classification accuracy/F1 (within seed variation on test):** Improved MARBERT achieved slightly higher 3-seed test means (`+0.0071` F1-PN, `+0.0068` Accuracy, `+0.0074` Macro F1), with every class mean slightly higher (`+0.0072` Neg, `+0.0083` Neu, `+0.0069` Pos). **However**, because Improved MARBERT's test seed-to-seed std (`0.0117` F1-PN, `0.0161` Acc) is *larger* than these mean gaps (`0.0071` / `0.0068`), we do **not** claim the accuracy/F1 gap on the 343 test tweets as a statistically clear improvement over seed noise.
  3. **Improved vs. Original on probability calibration (clear measured difference):** Improved MARBERT cut test cross-entropy loss from `0.7370 ± 0.1529` (and `0.8015` for R-Drop-only) down to **`0.5697 ± 0.0707`**, lowered mean error confidence from `0.8713` to **`0.7819`**, and halved `>0.90`-confidence test errors (**`42.7 -> 21.0`** errors per seed).
- **Hypotheses (our interpretation):**
  - *Why MARBERT crushed LSTM:* 1,598 training tweets are far too few to learn Arabic dialectal vocabulary, morphology, and negation from scratch in a 12.8M-parameter random-init embedding + 1-layer LSTM (`train_loss` hit `0.0004` while `test_loss` diverged to `2.56`), whereas MARBERT starts with 1B-tweet representations.
  - *Why R-Drop + Label Smoothing behaved this way:* Label Smoothing directly curbed overconfident logits (`test_loss` `0.7370 -> 0.5697`) and prevented R-Drop from pushing errors to >90% confidence, while R-Drop helped resolve some mixed-sentiment Negative tweets (`يفششل ... يازين`) that Original misread as Positive. However, because Label Smoothing also softens probability gaps near the `Neutral` boundary, on a few borderline promotional/event tweets (e.g., MDLBeast) Improved MARBERT hedged toward `Neutral` instead of `Positive`, and on only 343 test tweets seed-44 variance kept the F1-PN difference within 1 standard deviation.
