"""Simple demo app (Gradio): type an Arabic review, see the predicted sentiment.

1. Train once with --save-model so the best weights are kept:
     python -m src.run_experiment --config configs/v4_extras.yaml --seed 1 --set batch_size=4 max_len=128 --save-model
2. Start the app (run from the repository root):
     python -m app.demo --model-dir results/processed/v4_extras/seed_1/model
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


def discover_checkpoints(search_root="results"):
    """Find saved checkpoint directories containing both model.pt and meta.json."""
    root = Path(search_root)
    if not root.exists():
        return []
    found = []
    for meta_path in sorted(root.rglob("meta.json")):
        ckpt_dir = meta_path.parent
        if (ckpt_dir / "model.pt").exists():
            found.append(str(ckpt_dir.as_posix()))
    return found


def load_model(model_dir):
    model_dir = Path(model_dir)
    meta = load_json(model_dir / "meta.json")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = MarbertClassifier(str(model_dir), len(meta["labels"]), meta["pooling"], pretrained=False)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, tokenizer, meta


def build_demo(model_dir=None, search_root="results"):
    """Load fine-tuned checkpoint(s) and wrap them in a Gradio interface. Returns (demo, predict)."""
    checkpoints = discover_checkpoints(search_root)
    if model_dir is not None:
        primary = str(Path(model_dir).as_posix())
        if primary not in checkpoints:
            checkpoints.insert(0, primary)
    else:
        if not checkpoints:
            raise FileNotFoundError(
                "No saved checkpoints found. Train a model with --save-model first, e.g.:\n"
                "  python -m src.run_experiment --config configs/v4_extras.yaml --seed 1 --set batch_size=4 max_len=128 --save-model"
            )
        preferred = next((c for c in checkpoints if "v4_extras" in c), checkpoints[0])
        primary = preferred

    cache = {}

    def _get_loaded(ckpt_path):
        if ckpt_path not in cache:
            cache[ckpt_path] = load_model(ckpt_path)
        return cache[ckpt_path]

    # Eagerly load the primary checkpoint so missing files fail fast.
    _, _, primary_meta = _get_loaded(primary)
    num_labels = len(primary_meta["labels"])

    def predict(text, checkpoint=primary):
        text = clean_text(text)  # the same pre-processing as in training
        if not text:
            return {}
        model, tokenizer, meta = _get_loaded(checkpoint or primary)
        enc = tokenizer(text, truncation=True, max_length=meta["max_len"], return_tensors="pt")
        with torch.no_grad():
            logits = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
        probs = torch.softmax(logits, dim=-1)[0].tolist()
        return {label: float(p) for label, p in zip(meta["labels"], probs)}

    with gr.Blocks(title="Arabic sentiment analysis with MARBERT") as demo:
        gr.Markdown(
            "# Arabic sentiment analysis with MARBERT\n"
            "Fine-tuned MARBERT (Abdul-Mageed et al., 2021) on Arabic hotel reviews."
        )
        ckpt_dropdown = gr.Dropdown(
            choices=checkpoints,
            value=primary,
            label="Model checkpoint",
            interactive=len(checkpoints) > 1,
        )
        text_input = gr.Textbox(lines=5, label="Arabic text", rtl=True)
        submit_btn = gr.Button("Predict", variant="primary")
        output_label = gr.Label(num_top_classes=num_labels, label="Predicted sentiment")
        gr.Examples(
            examples=[
                ["الفندق نظيف والموظفين محترمين والموقع ممتاز"],
                ["الخدمة سيئة جدا والغرف قذرة"],
            ],
            inputs=text_input,
        )
        submit_btn.click(fn=predict, inputs=[text_input, ckpt_dropdown], outputs=output_label)
        text_input.submit(fn=predict, inputs=[text_input, ckpt_dropdown], outputs=output_label)

    return demo, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None, help="checkpoint directory (auto-discovered under results/ if omitted)")
    ap.add_argument("--share", action="store_true", help="create a public link (useful on Colab)")
    args = ap.parse_args()
    demo, _ = build_demo(args.model_dir)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
