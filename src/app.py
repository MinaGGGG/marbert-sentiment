"""Gradio demo app: compare LSTM Baseline, Original MARBERT, and Improved MARBERT side by side."""

import html
import inspect
import json
import os
import re
import time

import gradio as gr
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from src.preprocess import clean_tweet
from src.settings import CHECKPOINTS_DIR, LABELS, MAX_LENGTH, METRICS_DIR, MODEL_NAME
from src.train_lstm import LSTMClassifier

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

MODEL_CARDS = [
    ("lstm", "LSTM Baseline", "1-layer LSTM", "Trained from scratch on SAtour"),
    ("original", "Original MARBERT", "Paper setup", "Pretrained MARBERT, standard CE"),
    ("improved", "Improved MARBERT", "Bonus (R-Drop + LS)", "R-Drop (α=0.5) + Label Smoothing (0.1)"),
]


def _load_cached(cls, *args, **kwargs):
    try:
        return cls.from_pretrained(*args, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(*args, **kwargs)


def _load_test_accuracies() -> dict:
    summary_path = METRICS_DIR / "test_results.json"
    if not summary_path.exists():
        return {}
    data = json.loads(summary_path.read_text(encoding="utf-8"))["main_models"]
    return {
        "lstm": f"{data['lstm']['summary']['accuracy']['mean'] * 100:.1f}%",
        "original": f"{data['marbert_original']['summary']['accuracy']['mean'] * 100:.1f}%",
        "improved": f"{data['marbert_improved']['summary']['accuracy']['mean'] * 100:.1f}%",
    }


def load_models():
    """Load tokenizer and seed-42 checkpoints for LSTM, Original MARBERT, and Improved MARBERT."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = _load_cached(AutoTokenizer, MODEL_NAME)
    hf_config = _load_cached(AutoConfig, MODEL_NAME, num_labels=len(LABELS))

    lstm_ckpt = torch.load(CHECKPOINTS_DIR / "lstm_seed42.pt", map_location=device, weights_only=True)
    cfg = lstm_ckpt["config"]
    lstm_model = LSTMClassifier(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_labels=cfg["num_labels"],
        dropout=cfg["dropout"],
        pad_id=cfg["pad_id"],
    ).to(device)
    lstm_model.load_state_dict(lstm_ckpt["model_state_dict"], strict=True)
    lstm_model.eval()

    models = {"lstm": lstm_model}
    for key, ckpt_name in [("original", "marbert_original_seed42.pt"), ("improved", "marbert_improved_seed42.pt")]:
        ckpt = torch.load(CHECKPOINTS_DIR / ckpt_name, map_location=device, weights_only=True)
        model = AutoModelForSequenceClassification.from_config(hf_config).to(device)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()
        models[key] = model

    return device, tokenizer, models, _load_test_accuracies()


def predict_all(text: str, device, tokenizer, models, test_accs: dict):
    """Preprocess text identically to training and run all three models side by side."""
    raw = (text or "").strip()
    if not raw:
        return _render_notice("Write an Arabic tweet or click an example below."), ""
    if not ARABIC_RE.search(raw):
        return _render_notice("Please enter Arabic text (the models were trained on Arabic tweets)."), ""

    cleaned = clean_tweet(raw).strip()
    if not cleaned:
        return _render_notice("Nothing remained after preprocessing. Try a longer tweet."), ""

    encoded = tokenizer(cleaned, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    lengths = attention_mask.sum(dim=1)

    probs_by_model = {}
    ms_by_model = {}
    with torch.no_grad():
        for key in ("lstm", "original", "improved"):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if key == "lstm":
                logits = models[key](input_ids, lengths)
            else:
                logits = models[key](input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_by_model[key] = (time.perf_counter() - t0) * 1000.0
            probs_by_model[key] = {name: float(probs[i]) for i, name in enumerate(LABELS)}

    return _render_cards(probs_by_model, ms_by_model, test_accs), cleaned


def _esc(x) -> str:
    return html.escape(str(x))


def _render_notice(msg: str) -> str:
    return f'<div class="notice">{_esc(msg)}</div>'


def _render_cards(probs_by_model: dict, ms_by_model: dict, test_accs: dict) -> str:
    tops = {k: max(v, key=v.get) for k, v in probs_by_model.items()}
    if len(set(tops.values())) == 1:
        lab = next(iter(tops.values()))
        banner = f'<div class="banner">All three models agree: <b class="t-{lab.lower()}">{_esc(lab)}</b></div>'
    else:
        banner = '<div class="banner split">The models disagree on this tweet</div>'

    cards = ""
    for key, title, badge, desc in MODEL_CARDS:
        p = probs_by_model[key]
        top = tops[key]
        conf = p[top]
        segs = "".join(
            f'<div class="seg seg-{lab.lower()}" style="flex:{max(p[lab], 0.0):.4f} 1 0%" '
            f'title="{_esc(lab)} {p[lab] * 100:.1f}%"></div>'
            for lab in LABELS
        )
        plist = "".join(
            f'<li class="{"top" if lab == top else ""}"><i class="dot dot-{lab.lower()}"></i>'
            f"<span>{_esc(lab)}</span><b>{p[lab] * 100:.1f}%</b></li>"
            for lab in LABELS
        )
        unsure = '<span class="unsure">Low confidence</span>' if conf < 0.5 else ""
        acc_row = f"<dt>3-seed test acc</dt><dd>{_esc(test_accs[key])}</dd>" if key in test_accs else ""
        stats = f'{acc_row}<dt>Ran in</dt><dd>{ms_by_model[key]:.0f} ms</dd>'
        card_cls = "card ours" if key == "improved" else "card"
        cards += (
            f'<div class="{card_cls}">'
            f'<div class="c-head"><b>{_esc(title)}</b><span class="badge">{_esc(badge)}</span></div>'
            f'<p class="c-desc">{_esc(desc)}</p>'
            f'<div class="pill pill-{top.lower()}">{_esc(top)}</div>'
            f'<div class="conf">{conf * 100:.1f}% confident {unsure}</div>'
            f'<div class="bar">{segs}</div>'
            f'<ul class="plist">{plist}</ul>'
            f'<dl class="stats">{stats}</dl>'
            "</div>"
        )
    return f'<div class="out">{banner}<div class="cards">{cards}</div></div>'


WARM_NEUTRAL = gr.themes.Color(
    c50="#faf9f5", c100="#f1efe8", c200="#e2dfd5", c300="#c9c5b8", c400="#a9a59a", c500="#8a867b",
    c600="#6b6860", c700="#4a4843", c800="#34332f", c900="#2a2926", c950="#1f1e1c",
)
TERRACOTTA = gr.themes.Color(
    c50="#fbf1ec", c100="#f6dfd3", c200="#edbfa8", c300="#e39d7c", c400="#da7d56", c500="#cf6a44",
    c600="#bf5b36", c700="#9c4a2c", c800="#7a3b24", c900="#5e2f1e", c950="#3a1c11",
)
_PAGE, _CARD, _SOFT, _LINE, _INK, _MUTED = "#1f1e1c", "#2a2926", "#34332f", "#3f3d38", "#f1efe8", "#a9a59a"

THEME = (
    gr.themes.Base(
        primary_hue=TERRACOTTA,
        neutral_hue=WARM_NEUTRAL,
        radius_size="lg",
        font=[gr.themes.GoogleFont("IBM Plex Sans Arabic"), "ui-sans-serif", "system-ui", "sans-serif"],
    ).set(
        body_background_fill=_PAGE, body_background_fill_dark=_PAGE,
        body_text_color=_INK, body_text_color_dark=_INK,
        body_text_color_subdued=_MUTED, body_text_color_subdued_dark=_MUTED,
        block_background_fill=_CARD, block_background_fill_dark=_CARD,
        block_border_color=_LINE, block_border_color_dark=_LINE,
        block_border_width="1px", block_shadow="none",
        block_label_text_color=_MUTED, block_label_text_color_dark=_MUTED,
        block_title_text_color=_INK, block_title_text_color_dark=_INK,
        input_background_fill=_PAGE, input_background_fill_dark=_PAGE,
        input_border_color=_LINE, input_border_color_dark=_LINE,
        input_placeholder_color=_MUTED, input_placeholder_color_dark=_MUTED,
        border_color_primary=_LINE, border_color_primary_dark=_LINE,
        background_fill_secondary=_SOFT, background_fill_secondary_dark=_SOFT,
        button_primary_background_fill="#bf5b36", button_primary_background_fill_dark="#bf5b36",
        button_primary_background_fill_hover="#cf6a44", button_primary_background_fill_hover_dark="#cf6a44",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        button_secondary_background_fill=_SOFT, button_secondary_background_fill_dark=_SOFT,
        button_secondary_background_fill_hover="#3f3d38", button_secondary_background_fill_hover_dark="#3f3d38",
        button_secondary_text_color=_INK, button_secondary_text_color_dark=_INK,
        button_secondary_border_color=_LINE, button_secondary_border_color_dark=_LINE,
    )
)

FORCE_DARK_JS = """() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'dark') {
    u.searchParams.set('__theme', 'dark');
    window.location.replace(u.toString());
  }
}"""

CSS = """
:root { --page:#1f1e1c; --card:#2a2926; --soft:#34332f; --line:#3f3d38;
        --ink:#f1efe8; --muted:#a9a59a; --accent:#bf5b36; --accent-hi:#e0875f;
        --neg:#ee8d94; --neu:#b9b5a9; --pos:#7fcbad; }
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; color: var(--ink); }
.app-head { padding: 8px 2px 6px; }
.app-head h1 { font-size: 1.85rem; font-weight: 700; margin: 0 0 6px; color: var(--ink); }
.app-head p { margin: 0; color: var(--muted); line-height: 1.55; font-size: 1rem; }
#tweet-in textarea { font-size: 1.3rem; line-height: 1.85; color: var(--ink); }
.ex-title { margin: 6px 0 2px; font-size: .92rem; color: var(--muted); }
.chips-row { flex-wrap: wrap !important; gap: 8px !important; }
.chips-row > button.ex-chip { flex: 0 1 auto !important; min-width: 0 !important; }
button.ex-chip {
  direction: rtl; font-weight: 400 !important; font-size: .96rem !important;
  background: var(--card) !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; box-shadow: none !important;
  border-radius: 999px !important; padding: 6px 14px !important;
}
button.ex-chip:hover { border-color: var(--accent-hi) !important; background: var(--soft) !important; }
.t-negative { color: var(--neg); } .t-neutral { color: var(--neu); } .t-positive { color: var(--pos); }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-inline-end: 8px; }
.dot-negative { background: var(--neg); } .dot-neutral { background: var(--neu); } .dot-positive { background: var(--pos); }
.out { direction: ltr; }
.banner { padding: 11px 16px; border-radius: 12px; margin-bottom: 14px; font-weight: 500;
          background: var(--card); border: 1px solid var(--line); color: var(--ink); }
.banner.split { background: #3a2c26; border-color: #6b4433; }
.cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px 18px 14px; }
.card.ours { border: 2px solid var(--accent-hi); padding: 17px 17px 13px; }
.c-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.c-head b { font-size: 1.06rem; color: var(--ink); }
.badge { font-size: .78rem; padding: 2px 9px; border-radius: 999px; background: var(--soft); color: var(--muted); border: 1px solid var(--line); white-space: nowrap; }
.card.ours .badge { background: var(--accent); color: #fff; border-color: var(--accent); }
.c-desc { margin: 4px 0 12px; color: var(--muted); font-size: .9rem; line-height: 1.45; min-height: 2.4em; }
.pill { display: inline-block; padding: 5px 16px; border-radius: 999px; font-weight: 700; font-size: 1.3rem; }
.pill-negative { background: #46292d; color: var(--neg); }
.pill-neutral  { background: #3b3935; color: var(--neu); }
.pill-positive { background: #1f3b31; color: var(--pos); }
.conf { margin: 8px 0 12px; color: var(--muted); font-size: .95rem; }
.unsure { margin-inline-start: 6px; padding: 1px 8px; border-radius: 999px; background: #4a3b1c; color: #f0c674; font-size: .8rem; }
.bar { display: flex; gap: 2px; height: 12px; border-radius: 999px; overflow: hidden; background: var(--soft); }
.seg-negative { background: #d9606d; } .seg-neutral { background: #8e8a7f; } .seg-positive { background: #4fae8a; }
.plist { list-style: none; margin: 12px 0 10px; padding: 0; }
.plist li { display: flex; align-items: center; padding: 4px 0; color: var(--muted); font-size: .95rem; }
.plist li span { flex: 1; }
.plist li b { font-weight: 500; font-variant-numeric: tabular-nums; }
.plist li.top { color: var(--ink); } .plist li.top b { font-weight: 700; }
.stats { display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; margin: 0; padding-top: 10px;
         border-top: 1px solid var(--line); font-size: .85rem; }
.stats dt { color: var(--muted); } .stats dd { margin: 0; text-align: right; color: var(--ink); font-variant-numeric: tabular-nums; }
.notice { padding: 28px 18px; text-align: center; color: var(--muted); background: var(--card); border: 1px dashed #55524b; border-radius: 16px; }
@media (max-width: 860px) { .cards { grid-template-columns: 1fr; } .c-desc { min-height: 0; } }
"""

_STYLE_IN_BLOCKS = "css" in inspect.signature(gr.Blocks.__init__).parameters

EXAMPLES = [
    "والله تجاوز تخيلاتنا موسم الرياض",
    "شكرا هيئه الترفيه شكرا تركي ال الشيخ تصويري لليله النمبر ون محمد رمضان الرياض",
    "موسم جده يفششل يازين موسم الرياض بس",
    "الأسعار مبالغ فيها جدا والزحمة لا تطاق بصراحة تجربة سيئة",
    "رئيس هيئه الترفيه تركي ال الشيخ يفتتح منطقه بوليفارد رياض سيتي ضمن فعاليات موسم الرياض",
    "لوسمحتوا فيه امكانيه اغير تاريخ حجزي لتذاكر ونترلاند",
    "العيال بحفله موضي الشمراني عباره كرينج احتاج اغسل عيوني",
    "بكره نولعها بمدل بيست واليوم والي الاحد ان شاء الله راح نحضر حفل مدل بيست",
    "خايفه اروح ونترلاند وفجاه القاني محتوي بتيك توك",
    "انصحك بمهرجان شتاء جازان ومهرجان العسل",
    "@RiyadhSeason #موسم_الرياض أجواء جميلة جداً https://t.co/demo",
    "فعاليات البوليفارد رائعةٌ ومُنظّمة بشكلٍ مميز @VisitSaudi #الرياض https://visitsaudi.com",
]


def build_app() -> gr.Blocks:
    device, tokenizer, models, test_accs = load_models()

    def run_compare(text):
        return predict_all(text, device, tokenizer, models, test_accs)

    def clear_all():
        return "", _render_notice("Write an Arabic tweet or click an example below."), ""

    blocks_kwargs = {"title": "Arabic Sentiment Analysis — LSTM vs. Original vs. Improved MARBERT"}
    if _STYLE_IN_BLOCKS:
        blocks_kwargs.update(theme=THEME, css=CSS, js=FORCE_DARK_JS)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            '<div class="app-head"><h1>Arabic Sentiment Analysis — SAtour</h1>'
            f"<p>Enter an Arabic tweet to compare all three models side by side "
            f"(1-Layer LSTM Baseline, Original MARBERT, and Improved MARBERT) on {_esc(device)}.</p></div>"
        )

        tweet_box = gr.Textbox(
            label="Arabic tweet",
            placeholder="اكتب تغريدة عربية هنا...",
            lines=3,
            rtl=True,
            elem_id="tweet-in",
        )
        with gr.Row():
            predict_btn = gr.Button("Compare Models", variant="primary", scale=3)
            clear_btn = gr.Button("Clear", scale=1)

        gr.HTML('<div class="ex-title">Try an example tweet</div>')
        with gr.Row(elem_classes="chips-row"):
            ex_buttons = [
                gr.Button(t if len(t) <= 36 else t[:35].rstrip() + "…", size="sm", elem_classes="ex-chip")
                for t in EXAMPLES
            ]

        result_html = gr.HTML(_render_notice("Write an Arabic tweet or click an example below."))
        cleaned_box = gr.Textbox(
            label="Preprocessed text (same paper §3.1.2 rules as training)",
            interactive=False,
            rtl=True,
        )

        predict_btn.click(run_compare, inputs=tweet_box, outputs=[result_html, cleaned_box])
        tweet_box.submit(run_compare, inputs=tweet_box, outputs=[result_html, cleaned_box])
        clear_btn.click(clear_all, inputs=None, outputs=[tweet_box, result_html, cleaned_box])

        for btn, ex in zip(ex_buttons, EXAMPLES):
            btn.click(lambda t=ex: t, inputs=None, outputs=tweet_box).then(
                run_compare, inputs=tweet_box, outputs=[result_html, cleaned_box]
            )

    return demo


if __name__ == "__main__":
    app = build_app()
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    launch_kwargs = {} if _STYLE_IN_BLOCKS else {"theme": THEME, "css": CSS, "js": FORCE_DARK_JS}
    try:
        app.launch(server_name="0.0.0.0", server_port=port, **launch_kwargs)
    except OSError:
        app.launch(server_name="0.0.0.0", server_port=port + 1, **launch_kwargs)
