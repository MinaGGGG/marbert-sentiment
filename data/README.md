# Data

The raw data is **not** copied into this repository. Download it and build the splits (see the main README, section 1):

```bash
git clone https://github.com/hadyelsahar/large-arabic-sentiment-analysis-resouces data/raw/elsahar
python -m src.prepare_data --input data/raw/elsahar/datasets/HTL.csv --text-col text --label-col polarity \
       --label-map "1:positive,0:neutral,-1:negative" --out-dir data/processed
```

* **Dataset:** HTL = hotel reviews scraped from TripAdvisor, from *Building Large Arabic Multi-domain Resources for
  Sentiment Analysis* (Hady ElSahar and Samhaa R. El-Beltagy, CICLing 2015). Labels are derived automatically from the
  star rating: `1` positive, `0` neutral, `-1` negative. Check the repository's page for its licence and terms of use.
* Other files of the same repository work with the same command (change `HTL.csv`): `RES.csv` (restaurants),
  `PROD.csv` (products), `MOV.csv` (movies), `ATT.csv` (attractions - different column layout, needs `--text-col`/`--label-col` adjusted).
* The **paper's own dataset** for the "beat the paper" bonus claim (e.g. HARD or LABR) goes to `data/paper_dataset/`
  with the same script (`--out-dir data/paper_dataset`, adjust `--text-col`, `--label-col`, `--label-map` to its files).
* `prepare_data.py` writes `train.csv`, `val.csv`, `test.csv` (columns `text,label`), `labels.json` and `stats.json`.
