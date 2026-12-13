### Test results (mean ± std over seeds, %) - data: `processed`

| Model | Seeds | Accuracy | Macro-F1 | F1-PN | Best epoch (mean) |
|---|---|---|---|---|---|
| Paper: MARBERT on ArSAS (other dataset) | - | - | - | 93.00 | - |
| Ours: paper | 3 | 76.27 ± 0.91 | 76.28 ± 0.84 | 79.15 ± 1.29 | 12.3 |
| Ours: v4_extras | 3 | 78.75 ± 1.76 | 78.79 ± 1.88 | 81.25 ± 1.23 | 8.0 |
| Ours: baseline_bilstm | 3 | 53.57 ± 2.91 | 53.41 ± 2.91 | 56.54 ± 2.32 | 12.3 |

### Difference to `paper` on the test split (percentage points, mean over seeds)

| Model | Δ Accuracy | Δ Macro-F1 | Δ F1-PN |
|---|---|---|---|
| v4_extras | +2.47 | +2.51 | +2.09 |
| baseline_bilstm | -22.71 | -22.87 | -22.61 |

### Validation results (best epoch, mean ± std over seeds, %)

| Model | Seeds | Accuracy | Macro-F1 | F1-PN |
|---|---|---|---|---|
| paper | 3 | 84.06 ± 0.25 | 84.19 ± 0.23 | 86.78 ± 0.09 |
| v4_extras | 3 | 85.96 ± 0.76 | 86.05 ± 0.66 | 87.72 ± 0.56 |
| baseline_bilstm | 3 | 63.60 ± 0.88 | 63.54 ± 0.97 | 65.45 ± 1.06 |

### Per-class test results (mean over seeds, %)

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| paper | negative | 74.31 | 84.47 | 79.04 | 73 |
| paper | neutral | 77.91 | 64.68 | 70.54 | 84 |
| paper | positive | 77.25 | 81.48 | 79.27 | 72 |
| v4_extras | negative | 79.95 | 85.39 | 82.55 | 73 |
| v4_extras | neutral | 78.73 | 70.24 | 73.88 | 84 |
| v4_extras | positive | 78.45 | 81.94 | 79.95 | 72 |
| baseline_bilstm | negative | 53.57 | 64.84 | 58.64 | 73 |
| baseline_bilstm | neutral | 54.36 | 41.67 | 47.16 | 84 |
| baseline_bilstm | positive | 53.11 | 56.02 | 54.45 | 72 |
