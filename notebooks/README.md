# Notebooks

Five notebooks that walk through the whole project in order. They contain **no training code of their own**: every
training / evaluation step calls the project's modules in `src/` (the same code as the command line), so the notebooks
and the commands in the main README give identical results. Each ends with a "Be ready to explain" list for the discussion.

| # | Notebook | What it does | Needs |
|---|---|---|---|
| 01 | `01_data_preparation.ipynb` | download the hotel reviews, show the paper's pre-processing, make the 80/10/10 split, check balance / leakage / review lengths | internet |
| 02 | `02_marbert_paper_recipe.ipynb` | time a short run, fine-tune MARBERT with the paper's settings, metrics, curves, confusion matrix, paper reference, error analysis | GPU, 01 |
| 03 | `03_bilstm_baseline.ipynb` | train the BiLSTM baseline on the same split and compare it with MARBERT | 01 (GPU optional) |
| 04 | `04_bonus_improve_the_model.ipynb` | screen the variants on validation, pick one, 3 seeds original vs modified, with/without table, optional run on the paper's dataset | GPU, 01-03, hours |
| 05 | `05_results_and_demo.ipynb` | the report table, comparison charts, learning curves, confusion matrices, Gradio demo | 02-04 |

## Running them

* **Colab:** upload `marbert-sentiment-project.zip` in the Files panel (the first cell unzips it), choose *Runtime → Change runtime type → GPU*, run the cells top to bottom. Colab deletes files when the runtime is recycled, so set `BACKUP_TO_DRIVE = True` in the optional cell to copy `results/` to Google Drive.
* **Kaggle:** switch on **Internet** and a GPU in the notebook settings, upload the zip as an input or to the working folder and copy it next to the notebook.
* **Locally / from GitHub:** open the notebooks from the project folder, or set `REPO_URL` in the first cell.
* The first cell runs `pip install -r requirements.txt`; set `INSTALL_REQUIREMENTS = False` if you already have the packages.

## Smoke-test mode

`SMOKE_TEST = True` in the first cell switches to a tiny randomly initialised BERT and a few hundred reviews, writes to
`results_smoke/` instead of `results/`, and finishes each notebook in minutes on a CPU. The numbers are meaningless; it only
shows that the notebook runs in your environment. Switch it back to `False` for real work.
