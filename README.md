# MARBERT fine-tuning for Arabic sentiment analysis (paper re-implementation)

Re-implementation of the fine-tuning recipe of **ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic**
(Abdul-Mageed, Elmadany, Nagoudi - ACL-IJCNLP 2021), applied to a **different dataset** of the same task, with a
simple BiLSTM baseline, a bonus experiment (original vs. modified model) and a small demo app.

| | |
|---|---|
| Topic (course) | Transformers - fine-tuning an Arabic BERT encoder |
| Paper's model | MARBERT (BERT-base, 12 layers / 768 hidden / 12 heads, 100K WordPiece vocabulary, pre-trained on 1B Arabic tweets) |
| Task | Sentiment analysis (paper: 17 datasets, Tables 3-4) |
| **New dataset** | Hotel reviews (`HTL.csv`) from *Large Multi-Domain Resources for Arabic Sentiment Analysis* (ElSahar & El-Beltagy, CICLing 2015) - 15,572 reviews, 3 classes |
| Baseline | Word embeddings -> one BiLSTM layer -> linear |
| Metrics | Paper: F1-PN (macro-F1 of positive and negative) and accuracy. Plus macro-F1, per-class precision/recall/F1, confusion matrix |

> **Status - read this first.** Everything was executed end-to-end on a CPU with a tiny randomly initialised BERT
> (`scripts/make_tiny_model.py`) to check the code: data preparation on the real hotel-review file, training loop,
> best-epoch selection on validation, one-time test evaluation, metrics, plots, baseline, the complete bonus flow,
> summary tables, the demo app, and all five notebooks (run in their `SMOKE_TEST` mode with a Jupyter kernel). **The real MARBERT fine-tuning and the GPU path (fp16) were not run** (no GPU and no
> Hugging Face access where this was written), so **this repository contains no accuracy results**. Your runs produce them.
> Please also open <https://huggingface.co/UBC-NLP> once and confirm the model id `UBC-NLP/MARBERT` (and `UBC-NLP/ARBERT`).

## 1. Setup (Colab / Kaggle with a free GPU)

```bash
pip install -r requirements.txt
git clone https://github.com/hadyelsahar/large-arabic-sentiment-analysis-resouces data/raw/elsahar   # the dataset (note the repo's spelling)
python -m src.prepare_data --input data/raw/elsahar/datasets/HTL.csv --text-col text --label-col polarity \
       --label-map "1:positive,0:neutral,-1:negative" --out-dir data/processed
```
(In a notebook put `!` in front of each command.) `prepare_data` applies the paper's pre-processing, removes empty and
duplicate texts, and writes a stratified **80/10/10** split with a fixed seed (42) - the same rule the paper uses when
a dataset has no official split. Expected output: 15,572 raw reviews -> 15,571 after de-duplication -> train/val/test =
12,456 / 1,557 / 1,558 with classes negative / neutral / positive (train: 2,117 / 1,720 / 8,619). Details are in
`data/processed/stats.json`. The split is created once and reused by *every* experiment.

## 2. Run the experiments

> **Prefer notebooks?** `notebooks/` contains the same workflow as five notebooks (data -> paper model -> baseline -> bonus -> results and demo),
> made for Colab / Kaggle; see `notebooks/README.md`. They call the same code as the commands below.

```bash
# 1) The paper's model with the paper's settings (25 epochs; keep the best epoch chosen on validation)
python -m src.run_experiment --config configs/paper.yaml --seed 42 --save-model
# 2) The BiLSTM baseline on the same split
python -m src.run_baseline --config configs/baseline_bilstm.yaml --seed 42
# 3) Bonus: original vs modified, 3 seeds each (resumable, see section 4)
bash scripts/run_bonus.sh
# 4) Report tables (mean ± std over seeds, per-class table, paper's number for reference)
python -m src.summarize --experiments paper v2_lr_schedule baseline_bilstm --seeds 1 2 3 --paper-dataset HARD
```
Every run writes to `results/<data>/<config>/seed_<seed>/`: `history.csv`, `curves.png` (training/validation curves),
`run_summary.json`, and (when the test split is used) `test_confusion_matrix.{csv,png}`, `test_per_class_report.csv`,
`test_predictions.csv`. `python -m src.run_experiment --help` lists all options (`--set key=value` overrides any config value).

**Compute planning (a rough guess - I could not time it on a GPU).** On a T4 expect about 3 minutes per epoch at
`max_len: 256`, i.e. roughly 75-90 minutes for the 25-epoch recipe. Measure first with
`--set epochs=1 max_train_samples=2000`. If a run would exceed ~2 hours, lower `max_len` (e.g. 128) or
`max_train_samples` and say so in the report (the guidelines ask you to justify every change).

## 3. What the paper does and where it is in the code

| Paper (Sec. 3.4 / 4.1) | Here |
|---|---|
| Light pre-processing: remove diacritics, replace URLs / mentions / hashtags by `URL` / `USER` / `HASHTAG` | `src/preprocess.py` |
| MARBERT encoder, fine-tuned end to end | `src/models.py` -> `MarbertClassifier` (pooled `[CLS]` -> dropout 0.1 -> linear) |
| Adam, learning rate 2e-6, batch size 32, max sequence length 256, 25 epochs | `configs/paper.yaml` |
| Best epoch chosen on development data; F1-PN reported | `src/engine.py` -> `fit()`; `src/evaluation.py` -> `compute_metrics()` |

Things the paper does **not** say, so I made an assumption (put them in your report): classification head (standard BERT
head), dropout 0.1, plain cross-entropy loss, **no** warm-up/scheduler (constant learning rate), gradient clipping at 1.0
(BERT default), selection metric = validation F1-PN. Differences on purpose: PyTorch + Hugging Face instead of the
TensorFlow BERT code; mixed precision (fp16) for speed; dynamic padding (same result as padding to 256, faster).
One more difference worth discussing: for datasets without a development split the paper picked the best epoch on the
**test** set (its footnote 12). The guidelines forbid that, so here the best epoch is always chosen on the validation split.

## 4. Bonus: improving the model

`configs/v*.yaml` list only what they change (`base:` points to the config they start from):

| Variant | Change | Idea |
|---|---|---|
| `paper` (original) | - | the paper's recipe |
| `v1_mean_pool` | mean of all token vectors instead of the pooled `[CLS]` | MARBERT was pre-trained without next-sentence prediction, the only objective that trains BERT's pooler layer, so the pooler is probably untrained |
| `v2_lr_schedule` | AdamW, lr 2e-5, weight decay 0.01, 10% warm-up + linear decay, 5 epochs | 2e-6 with a constant rate learns very slowly; the standard BERT recipe converges in a few epochs |
| `v3_combined` | v2 + v1 | |
| `v4_extras` | v3 + layer-wise learning-rate decay 0.9 + label smoothing 0.1 | keep lower layers closer to the pre-trained weights; softer targets |

`bash scripts/run_bonus.sh` follows the guidelines' rules: **stage 1** screens every variant with one seed (42) on the
validation split only (`--no-test`, the test split is not touched) and picks the best by validation F1-PN
(`src/select_variant.py`; this table is also your "with and without each change" ablation). **Stage 2** trains the original and
the chosen variant 3 times each (seeds 1, 2, 3) on the same split, evaluates the test split once per run, and
`src/summarize.py` reports the averages. Whether any variant really beats the original is something only your runs can tell;
if none does, report that honestly - the comparison still counts.
To claim that you beat **the paper itself**, prepare the paper's dataset (e.g. HARD or LABR) with `prepare_data.py --out-dir data/paper_dataset`
and run `DATA=data/paper_dataset bash scripts/run_bonus.sh`.
A fast dry run of the whole flow (tiny numbers, only to check for crashes): `OUT=results_dryrun EXTRA_SET="epochs=1 max_train_samples=300" bash scripts/run_bonus.sh`.

**Demo app (bonus):** `python -m app.demo --model-dir results/processed/paper/seed_42/model` (needs a run made with `--save-model`;
add `--share` in Colab for a public link).

**Smoke test without any download:** `python scripts/make_tiny_model.py` then add
`--set model_name=tiny_bert epochs=2 max_train_samples=800 batch_size=16 max_len=64 fp16=false` to any `run_experiment` command.

## 5. Guidelines checklist

| Requirement | Where |
|---|---|
| Same layers and settings as the paper; say why if changed | `configs/paper.yaml` (comments mark `[paper]` vs `[assumed]`), section 3 |
| Train / validation / test split; tune on validation; test once | `src/prepare_data.py`; `src/engine.py` (`run_and_report`: the only test evaluation); `--no-test` |
| Simple baseline on the same split | `src/run_baseline.py`, `configs/baseline_bilstm.yaml` |
| Paper's metrics + accuracy, confusion matrix, per-class P/R/F1 | `src/evaluation.py` |
| Training and validation curves | `curves.png` in every run folder |
| Fixed random seeds | `src/utils.py` -> `set_seed`; split seed 42; training seeds 42 / 1, 2, 3 |
| Bonus: 3 seeds, validation-based choice, with/without results | section 4 |
| Bonus: demo app | `app/demo.py` |
| Report "new dataset" (link, samples, classes, split sizes) | section 1 and `data/processed/stats.json` |
| Report "preprocessing steps" | `src/preprocess.py`, `src/prepare_data.py` (docstring) |
| Report "block diagram with layer sizes" | token ids -> embeddings (100K x 768) -> 12 x encoder layer (768 hidden, 12 heads, 3072 feed-forward) -> pooled `[CLS]` (768) -> dropout 0.1 -> linear 768 -> 3 |
| Report "results table" | `results/processed/summary.md` after `src.summarize` |

**Still to do by you:** the report, presentation and cover sheet; the "why do our results differ from the paper's"
discussion (use the real numbers); confirming with your instructor that this dataset is acceptable (I did not find it in the
paper's dataset lists - Appendices A-F, including the sources AraNETSent is built from - but check them yourselves); and reading the code so you can explain it.

## 6. Cheat-sheet for the live discussion

| If you are asked to change ... | Do this |
|---|---|
| learning rate / epochs / batch size / max length / dropout | edit `lr` / `epochs` / `batch_size` / `max_len` / `dropout` in the YAML, or `--set lr=1e-5` |
| number of LSTM units | `hidden_size` in `configs/baseline_bilstm.yaml` |
| ARBERT instead of MARBERT | `--set model_name=UBC-NLP/ARBERT` |
| the pooling / head | `pooling: cls_pooler / cls_hidden / mean` (`src/models.py`) |
| where the best epoch is chosen | `fit()` in `src/engine.py` (`best` dictionary) |
| where the test set is used | the `if test_loader is not None` block in `run_and_report()` (`src/engine.py`) |
| how F1-PN is computed | `compute_metrics()` in `src/evaluation.py` |

## 7. Layout

```
configs/            paper.yaml, v1..v4 variants, baseline_bilstm.yaml
src/                preprocess, prepare_data, data, models, engine, evaluation, run_experiment, run_baseline, select_variant, summarize, utils
scripts/            run_bonus.sh, make_tiny_model.py
notebooks/          01 data, 02 paper model, 03 baseline, 04 bonus, 05 results + demo (Colab / Kaggle friendly)
app/demo.py         Gradio demo
paper_reference/    the paper's reported sentiment results (Tables 3-4), used by summarize.py
data/               (generated) raw/ and processed/ - not included, see section 1
```
