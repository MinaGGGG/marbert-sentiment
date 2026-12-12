### Test results (mean ± std over seeds, %) - data: `processed`

| Model | Seeds | Accuracy | Macro-F1 | F1-PN | Best epoch (mean) |
|---|---|---|---|---|---|
| Paper: MARBERT on HARD (other dataset) | - | 96.17 | - | - | - |
| Ours: paper | 3 | 86.03 ± 0.62 | 76.09 ± 1.59 | 88.56 ± 0.62 | 3.3 |
| Ours: v4_extras | 3 | 86.33 ± 0.59 | 76.20 ± 0.92 | 88.81 ± 0.69 | 3.7 |
| Ours: baseline_bilstm | 3 | 80.94 ± 1.23 | 66.56 ± 2.17 | 81.41 ± 1.78 | 4.3 |

### Difference to `paper` on the test split (percentage points, mean over seeds)

| Model | Δ Accuracy | Δ Macro-F1 | Δ F1-PN |
|---|---|---|---|
| v4_extras | +0.30 | +0.11 | +0.25 |
| baseline_bilstm | -5.09 | -9.54 | -7.15 |

### Validation results (best epoch, mean ± std over seeds, %)

| Model | Seeds | Accuracy | Macro-F1 | F1-PN |
|---|---|---|---|---|
| paper | 3 | 86.45 ± 0.26 | 76.70 ± 0.42 | 88.83 ± 0.16 |
| v4_extras | 3 | 86.83 ± 0.19 | 76.95 ± 0.51 | 88.69 ± 0.18 |
| baseline_bilstm | 3 | 81.35 ± 0.27 | 66.91 ± 0.98 | 81.70 ± 0.76 |

### Per-class test results (mean over seeds, %)

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| paper | negative | 80.23 | 87.80 | 83.81 | 265 |
| paper | neutral | 53.28 | 49.30 | 51.16 | 215 |
| paper | positive | 93.70 | 92.92 | 93.31 | 1078 |
| v4_extras | negative | 81.56 | 87.04 | 84.17 | 265 |
| v4_extras | neutral | 54.82 | 47.75 | 50.99 | 215 |
| v4_extras | positive | 93.04 | 93.85 | 93.44 | 1078 |
| baseline_bilstm | negative | 73.52 | 71.57 | 72.36 | 265 |
| baseline_bilstm | neutral | 42.77 | 32.40 | 36.85 | 215 |
| baseline_bilstm | positive | 88.16 | 92.92 | 90.47 | 1078 |
