#!/usr/bin/env bash
# Bonus experiment: ORIGINAL (paper recipe) vs the best MODIFIED model.   Run from the repository root:
#     bash scripts/run_bonus.sh
#
# Every run is skipped if its results already exist, so you can stop and continue later (Colab limits!).
# Quick dry run of the whole flow (a few minutes, tiny numbers, only to check that nothing crashes):
#     OUT=results_dryrun EXTRA_SET="epochs=1 max_train_samples=300" bash scripts/run_bonus.sh
#
# Rules from the guidelines that this script follows:
#   * the change is chosen on the VALIDATION split only (stage 1 uses --no-test),
#   * the TEST split is evaluated once per final model (stage 2),
#   * each model is trained 3 times with different seeds and the average is reported,
#   * both models use the same data and the same split.
# To claim that you beat the PAPER itself, run the script a second time on the paper's dataset:
#     DATA=data/paper_dataset bash scripts/run_bonus.sh
set -e
DATA=${DATA:-data/processed}
OUT=${OUT:-results}
EXTRA_SET=${EXTRA_SET:-}
VARIANTS="v1_mean_pool v2_lr_schedule v3_combined v4_extras"
SET_ARGS=${EXTRA_SET:+--set $EXTRA_SET}

echo "=== Stage 1: screening the variants (1 seed, validation only) ==="
for v in $VARIANTS; do
  python -m src.run_experiment --config configs/$v.yaml --data-dir "$DATA" --out-root "$OUT" --seed 42 --no-test $SET_ARGS
done
python -m src.select_variant --variants $VARIANTS --seed 42 --data-dir "$DATA" --results "$OUT"
BEST=$(cat "$OUT/$(basename "$DATA")/best_variant.txt")

echo "=== Stage 2: original vs $BEST, 3 seeds each, test evaluated once per run ==="
for seed in 1 2 3; do
  SAVE_FLAG=""
  if [ "$seed" -eq 1 ]; then
    SAVE_FLAG="--save-model"
  fi
  python -m src.run_experiment --config configs/paper.yaml --data-dir "$DATA" --out-root "$OUT" --seed $seed $SET_ARGS
  python -m src.run_experiment --config configs/$BEST.yaml --data-dir "$DATA" --out-root "$OUT" --seed $seed $SAVE_FLAG $SET_ARGS
  python -m src.run_baseline --config configs/baseline_bilstm.yaml --data-dir "$DATA" --out-root "$OUT" --seed $seed
done

echo "=== Summary ==="
python -m src.summarize --experiments paper "$BEST" baseline_bilstm --seeds 1 2 3 --data-dir "$DATA" --results "$OUT"
