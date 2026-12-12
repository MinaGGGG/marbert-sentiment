"""Simple demo app (Gradio): type an Arabic review, see the predicted sentiment.

1. Train once with --save-model so the best weights are kept:
     python -m src.run_experiment --config configs/v4_extras.yaml --seed 1 --set batch_size=4 max_len=128 --save-model
2. Start the app (run from the repository root):
     python -m app.demo --model-dir results/processed/v4_extras/seed_1/model (Best model from step 1)
     python -m app.demo --model-dir results/processed/paper/seed_42/model
"""
import argparse
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoTokenizer

from src.models import MarbertClassifier
from src.preprocess import clean_text
from src.utils import load_json


def load_model(model_dir):
    model_dir = Path(model_dir)
    meta = load_json(model_dir / "meta.json")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = MarbertClassifier(str(model_dir), len(meta["labels"]), meta["pooling"], pretrained=False)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.eval()
    return model, tokenizer, meta


def build_demo(model_dir):
    """Load the fine-tuned model and wrap it in a Gradio interface. Returns (interface, predict function)."""
    model, tokenizer, meta = load_model(model_dir)
    labels = meta["labels"]

    def predict(text):
        text = clean_text(text)  # the same pre-processing as in training
        if not text:
            return {}
        enc = tokenizer(text, truncation=True, max_length=meta["max_len"], return_tensors="pt")
        with torch.no_grad():
            logits = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        return {label: float(p) for label, p in zip(labels, probs)}

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Textbox(lines=5, label="Arabic text", rtl=True),
        outputs=gr.Label(num_top_classes=len(labels), label="Predicted sentiment"),
        examples=[["الفندق نظيف والموظفين محترمين والموقع ممتاز"], ["الخدمة سيئة جدا والغرف قذرة"]],
        title="Arabic sentiment analysis with MARBERT",
        description="Fine-tuned MARBERT (Abdul-Mageed et al., 2021) on Arabic hotel reviews.",
    )
    return demo, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--share", action="store_true", help="create a public link (useful on Colab)")
    args = ap.parse_args()
    demo, _ = build_demo(args.model_dir)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
