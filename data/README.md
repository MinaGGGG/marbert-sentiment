# Data

The raw data is **not** part of the model code. Download it and build the splits (see the main README, section 6):

```bash
git clone https://github.com/sbasabain/SAtour-A-dataset-with-Zero-shot-automatic-labelling-for-Arabic-short-text-Sentiment-Analysis data/raw/satour
python -m src.prepare_data --input "data/raw/satour/SAtour with zero-shot_Prediction.xlsx" \
       --text-col text --label-col sentiment \
       --label-map "Positive:positive,Neutral:neutral,Negative:negative" --out-dir data/processed
```

* **Dataset:** SAtour - *a dataset with zero-shot automatic labelling for Arabic short-text sentiment analysis*
  ([GitHub](https://github.com/sbasabain/SAtour-A-dataset-with-Zero-shot-automatic-labelling-for-Arabic-short-text-Sentiment-Analysis)). One Excel sheet with 2,293 rows and four columns:
  `text`, `sentiment`, `zeroshotlabelling`, `zero-shot labelling score`. Check the repository's page for its licence and terms of use.
* **Target column:** `sentiment` (the human label: 720 Positive / 842 Neutral / 731 Negative). `zeroshotlabelling` is the output of a
  zero-shot model, **not** ground truth, so it is never used for training or evaluation.
* **Cleaning:** 2,293 rows -> 2,283 after removing duplicated texts (10 rows). The texts are already free of URLs, mentions, hashtags and diacritics.
* **Split (seed 42, stratified):** train 1,826 / validation 228 / test 229 (see `data/processed/stats.json`).
* `prepare_data.py` accepts `.csv` and `.xlsx` files and writes `train.csv`, `val.csv`, `test.csv` (columns `text,label`), `labels.json` and `stats.json`.
* A different dataset works with the same script: change `--input`, `--text-col`, `--label-col` and `--label-map`.
* The **paper's own dataset** for the optional "beat the paper" bonus goes to `data/paper_dataset/` with the same script (`--out-dir data/paper_dataset`).
