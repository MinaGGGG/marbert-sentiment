"""Build a TINY, randomly initialised BERT with a character-level vocabulary.

Only for a one-minute smoke test of the whole pipeline on a CPU (no download, no GPU).
The numbers it produces mean nothing - the real runs use UBC-NLP/MARBERT.

  python scripts/make_tiny_model.py --data-dir data/processed --out-dir tiny_bert
  python -m src.run_experiment --config configs/paper.yaml --set model_name=tiny_bert epochs=2 \
      max_train_samples=800 batch_size=16 fp16=false --seed 1
"""
import argparse
from pathlib import Path

import pandas as pd
from transformers import BertConfig, BertModel, BertTokenizerFast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out-dir", default="tiny_bert")
    args = ap.parse_args()

    texts = pd.read_csv(Path(args.data_dir) / "train.csv", encoding="utf-8")["text"].astype(str)
    chars = sorted({c for t in texts for c in t if not c.isspace()})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(out / "vocab.txt"), do_lower_case=False).save_pretrained(out)
    config = BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=128, max_position_embeddings=512)
    BertModel(config).save_pretrained(out)
    print(f"tiny model written to {out}/ (vocab {len(vocab)})")


if __name__ == "__main__":
    main()
