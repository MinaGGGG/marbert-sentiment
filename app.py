"""Gradio demo: Baseline LSTM vs. Paper MARBERT vs. Improved MARBERT on Arabic tourism tweets.

One page: write (or pick) an Arabic tweet, see what all three models predict side by side,
and see exactly what each model reads after tokenization. Models run live on every click.
"""

import html
import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import gradio as gr
import torch
from transformers import AutoTokenizer

from src.models import ImprovedMARBERTClassifier, LSTMClassifier, MARBERTClassifier
from src.utils import CLASS_NAMES, ID2LABEL, get_device, preprocess_arabic_text

PROJECT_ROOT = Path(__file__).resolve().parent
CKPT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

MAX_WORDPIECES_SHOWN = 60
ARABIC_LETTERS = re.compile(r"[\u0600-\u06FF]")


# ----------------------------------------------------------------------------------------
# Inference engine
# ----------------------------------------------------------------------------------------
class SentimentDemoEngine:
    """Loads saved checkpoints for Baseline LSTM, Paper MARBERT, and Improved MARBERT."""

    def __init__(self, improved_tag: str = "improved_marbert", seed: int = 42) -> None:
        self.device = get_device()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained("UBC-NLP/MARBERT")
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained("UBC-NLP/MARBERT", local_files_only=True)

        # 1. Baseline 1-layer LSTM
        lstm_ckpt_path = CKPT_DIR / "baseline_lstm" / f"best_seed{seed}.pt"
        lstm_ckpt = torch.load(lstm_ckpt_path, map_location=self.device, weights_only=True)
        self.lstm_vocab: Dict[str, int] = lstm_ckpt["vocab"]
        self.lstm_max_len: int = lstm_ckpt["config"]["max_len"]
        self.lstm_model = LSTMClassifier(
            vocab_size=lstm_ckpt["config"]["vocab_size"],
            embed_dim=lstm_ckpt["config"]["embed_dim"],
            hidden_dim=lstm_ckpt["config"]["hidden_dim"],
            num_classes=3,
            dropout=lstm_ckpt["config"]["dropout"],
        ).to(self.device)
        self.lstm_model.load_state_dict(lstm_ckpt["model_state_dict"])
        self.lstm_model.eval()

        # 2. Paper MARBERT
        paper_ckpt_path = CKPT_DIR / "paper_marbert" / f"best_seed{seed}.pt"
        paper_ckpt = torch.load(paper_ckpt_path, map_location=self.device, weights_only=True)
        self.paper_max_len: int = paper_ckpt["max_length"]
        self.paper_model = MARBERTClassifier(
            model_name=paper_ckpt["model_name"], num_classes=3
        ).to(self.device)
        self.paper_model.load_state_dict(paper_ckpt["model_state_dict"])
        self.paper_model.eval()

        # 3. Improved MARBERT (Bonus)
        imp_ckpt_path = CKPT_DIR / improved_tag / f"best_seed{seed}.pt"
        imp_ckpt = torch.load(imp_ckpt_path, map_location=self.device, weights_only=True)
        self.imp_max_len: int = imp_ckpt["max_length"]
        self.imp_model = ImprovedMARBERTClassifier(
            model_name=imp_ckpt["model_name"],
            num_classes=3,
            variant=imp_ckpt["variant"],
            msd_dropout=imp_ckpt.get("msd_dropout", 0.3),
        ).to(self.device)
        self.imp_model.load_state_dict(imp_ckpt["model_state_dict"])
        self.imp_model.eval()

        self.param_counts: Dict[str, int] = {
            "baseline": sum(p.numel() for p in self.lstm_model.parameters()),
            "paper": sum(p.numel() for p in self.paper_model.parameters()),
            "improved": sum(p.numel() for p in self.imp_model.parameters()),
        }

    def _sync(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _transformer_probs(self, model, clean: str, max_len: int) -> List[float]:
        enc = self.tokenizer(
            clean,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        return torch.softmax(model(ids, mask), dim=-1)[0].cpu().tolist()

    @torch.no_grad()
    def predict(self, text: str) -> Optional[Dict]:
        """Returns None for empty input; otherwise cleaned text, tokens, probabilities and timings."""
        clean = preprocess_arabic_text(text)
        if not clean:
            return None

        # Baseline LSTM: whole words, unknown words become <UNK>
        t0 = time.perf_counter()
        unk_id = self.lstm_vocab["<UNK>"]
        words = clean.split()[: self.lstm_max_len]
        token_ids = [self.lstm_vocab.get(w, unk_id) for w in words] or [unk_id]
        lstm_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        lstm_lens = torch.tensor([len(token_ids)], dtype=torch.long, device=self.device)
        lstm_probs = torch.softmax(self.lstm_model(lstm_ids, lstm_lens), dim=-1)[0].cpu().tolist()
        self._sync()
        t1 = time.perf_counter()

        paper_probs = self._transformer_probs(self.paper_model, clean, self.paper_max_len)
        self._sync()
        t2 = time.perf_counter()

        imp_probs = self._transformer_probs(self.imp_model, clean, self.imp_max_len)
        self._sync()
        t3 = time.perf_counter()

        def as_dict(p: List[float]) -> Dict[str, float]:
            return {ID2LABEL[i]: float(p[i]) for i in range(3)}

        return {
            "clean": clean,
            "wordpieces": self.tokenizer.tokenize(clean),
            "lstm_words": [(w, w in self.lstm_vocab) for w in words],
            "probs": {
                "baseline": as_dict(lstm_probs),
                "paper": as_dict(paper_probs),
                "improved": as_dict(imp_probs),
            },
            "ms": {
                "baseline": (t1 - t0) * 1000,
                "paper": (t2 - t1) * 1000,
                "improved": (t3 - t2) * 1000,
            },
        }


# ----------------------------------------------------------------------------------------
# Presentation helpers (pure functions: data in, HTML out)
# ----------------------------------------------------------------------------------------
def _esc(x) -> str:
    return html.escape(str(x))


def _load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


MODEL_CARDS = [
    # key, title, badge, one-line description
    ("baseline", "Baseline LSTM", "Course baseline", "Trained from scratch on our tweets"),
    ("paper", "Paper MARBERT", "From the paper", "Pre-trained MARBERT, original recipe"),
    ("improved", "Improved MARBERT", "Our model", "Pre-trained MARBERT, our changes"),
]


def render_notice(message: str) -> str:
    return f'<div class="notice">{message}</div>'


def render_empty() -> str:
    return render_notice("Pick an example or write your own tweet, then press <b>Compare models</b>.")


def render_models(result: Dict, info: Dict[str, Dict[str, str]]) -> str:
    probs = result["probs"]
    tops = {k: max(v, key=v.get) for k, v in probs.items()}

    if len(set(tops.values())) == 1:
        lab = next(iter(tops.values()))
        banner = f'<div class="banner">All three models agree: <b class="t-{lab.lower()}">{_esc(lab)}</b></div>'
    else:
        banner = '<div class="banner split">The models disagree on this tweet</div>'

    cards = ""
    for key, title, badge, desc in MODEL_CARDS:
        p, top = probs[key], tops[key]
        conf = p[top]

        segs = "".join(
            f'<div class="seg seg-{lab.lower()}" style="flex:{max(p[lab], 0.0):.4f} 1 0%" '
            f'title="{_esc(lab)} {p[lab] * 100:.1f}%"></div>'
            for lab in CLASS_NAMES
        )
        plist = "".join(
            f'<li class="{"top" if lab == top else ""}"><i class="dot dot-{lab.lower()}"></i>'
            f"<span>{_esc(lab)}</span><b>{p[lab] * 100:.1f}%</b></li>"
            for lab in CLASS_NAMES
        )
        unsure = '<span class="unsure">Low confidence</span>' if conf < 0.5 else ""
        extra = info.get(key, {})
        stats = (
            f'<dt>Size</dt><dd>{_esc(extra.get("params", ""))}</dd>'
            + (f'<dt>Test accuracy</dt><dd>{_esc(extra["acc"])}</dd>' if extra.get("acc") else "")
            + f'<dt>Ran in</dt><dd>{result["ms"][key]:.0f} ms</dd>'
        )
        ours = " ours" if key == "improved" else ""
        cards += (
            f'<div class="card{ours}">'
            f'<div class="c-head"><b>{_esc(title)}</b><span class="badge">{_esc(badge)}</span></div>'
            f'<p class="c-desc">{_esc(desc)}</p>'
            f'<div class="pill pill-{top.lower()}">{_esc(top)}</div>'
            f'<div class="conf">{conf * 100:.0f}% confident {unsure}</div>'
            f'<div class="bar">{segs}</div>'
            f'<ul class="plist">{plist}</ul>'
            f'<dl class="stats">{stats}</dl>'
            "</div>"
        )
    return f'<div class="out">{banner}<div class="cards">{cards}</div></div>'


def render_tokens(result: Dict) -> str:
    pieces = result["wordpieces"]
    shown = pieces[:MAX_WORDPIECES_SHOWN]
    more = f'<span class="tk more">+{len(pieces) - len(shown)} more</span>' if len(pieces) > len(shown) else ""
    wp = "".join(f'<span class="tk" dir="ltr">{_esc(t)}</span>' for t in shown) + more

    words = result["lstm_words"]
    word_chips = "".join(
        f'<span class="tk{"" if known else " unk"}"'
        f'{"" if known else " title=&quot;Not in the baseline vocabulary, read as UNK&quot;"}>{_esc(w)}</span>'
        for w, known in words
    )
    n_unk = sum(1 for _, known in words if not known)

    return (
        '<div class="tok">'
        f'<h4>Text after light cleaning</h4><p class="clean" dir="rtl">{_esc(result["clean"])}</p>'
        f"<h4>MARBERT reads {len(pieces)} word pieces</h4>"
        f'<div class="chips" dir="rtl">{wp}</div>'
        "<small>Rare words are split into smaller pieces. A leading ## means the piece continues the previous one.</small>"
        f"<h4>The baseline LSTM reads {len(words)} whole words</h4>"
        f'<div class="chips" dir="rtl">{word_chips}</div>'
        f"<small>{n_unk} of {len(words)} words are outside its vocabulary and are read as UNK "
        "(dashed outline). MARBERT has no such blind spot.</small>"
        "</div>"
    )


# ----------------------------------------------------------------------------------------
# Styling: warm dark theme (charcoal-brown surfaces, cream text, terracotta accent)
# ----------------------------------------------------------------------------------------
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

# Gradio honours ?__theme=dark, so reload once with it if the browser prefers light.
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

/* header */
.app-head { padding: 8px 2px 4px; }
.app-head h1 { font-size: 1.85rem; font-weight: 700; margin: 0 0 6px; letter-spacing: -0.01em; color: var(--ink); }
.app-head p { margin: 0; max-width: 66ch; color: var(--muted); line-height: 1.6; font-size: 1.02rem; }

/* input */
#tweet-in textarea { font-size: 1.35rem; line-height: 1.9; color: var(--ink); }
#tweet-in label, #tweet-in label span { direction: ltr; text-align: left; }
.ex-title { margin: 4px 0 0; font-size: .92rem; color: var(--muted); }
.chips-row { flex-wrap: wrap !important; gap: 8px !important; }
.chips-row > button.ex-chip { flex: 0 1 auto !important; min-width: 0 !important; }
button.ex-chip {
  direction: rtl; font-weight: 400 !important; font-size: 1rem !important; line-height: 1.5;
  background: var(--card) !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; box-shadow: none !important; border-radius: 999px !important;
  padding: 6px 14px !important;
}
button.ex-chip:hover { border-color: var(--accent-hi) !important; background: var(--soft) !important; }

/* sentiment colours */
.t-negative { color: var(--neg); } .t-neutral { color: var(--neu); } .t-positive { color: var(--pos); }
.dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-inline-end: 8px; flex: none; }
.dot-negative { background: var(--neg); } .dot-neutral { background: var(--neu); } .dot-positive { background: var(--pos); }

/* results */
.out { direction: ltr; }
.banner { padding: 11px 16px; border-radius: 12px; margin-bottom: 14px; font-weight: 500;
          background: var(--card); border: 1px solid var(--line); color: var(--ink); }
.banner.split { background: #3a2c26; border-color: #6b4433; }
.cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px 18px 14px; }
.card.ours { border: 2px solid var(--accent-hi); padding: 17px 17px 13px; }
.c-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.c-head b { font-size: 1.08rem; color: var(--ink); }
.badge { font-size: .78rem; padding: 2px 9px; border-radius: 999px; background: var(--soft); color: var(--muted);
         border: 1px solid var(--line); white-space: nowrap; }
.card.ours .badge { background: var(--accent); color: #fff; border-color: var(--accent); }
.c-desc { margin: 4px 0 14px; color: var(--muted); font-size: .9rem; line-height: 1.45; min-height: 2.6em; }
.pill { display: inline-block; padding: 5px 16px; border-radius: 999px; font-weight: 700; font-size: 1.35rem; }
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

/* tokens */
.tok h4 { margin: 16px 0 6px; font-size: .95rem; color: var(--ink); }
.tok h4:first-child { margin-top: 0; }
.tok small { display: block; margin-top: 6px; color: var(--muted); line-height: 1.5; }
.tok .clean { font-size: 1.15rem; line-height: 1.9; margin: 0; color: var(--ink); }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.tk { padding: 2px 10px; border-radius: 8px; font-size: 1rem; background: var(--soft); color: var(--ink); border: 1px solid var(--line); }
.tk.unk { border-style: dashed; background: transparent; color: var(--muted); }
.tk.more { border-style: dotted; background: transparent; }

.notice { padding: 34px 18px; text-align: center; color: var(--muted); line-height: 1.7;
          background: var(--card); border: 1px dashed #55524b; border-radius: 16px; }

@media (max-width: 860px) { .cards { grid-template-columns: 1fr; } .c-desc { min-height: 0; } }
"""

# Gradio 5 takes theme/css/js in gr.Blocks(); Gradio 6 moved them to launch(). Support both.
_STYLE_IN_BLOCKS = "css" in inspect.signature(gr.Blocks.__init__).parameters

EXAMPLES = [
    "خايفه اروح ونترلاند وفجاه القاني محتوي بتيك توك",
    "مالك عذر ما تزور موسم الرياض الفنادق والتذاكر تقدر تسددها دفعات ولو حجزك اقل ريال تقدر تسدده بعد سفرتك مايبيلها بطاقه ائتمانيه والفوايد صفر مالك عذر تخيل اكثر",
    "الوضع اليوم يحتاج موضي الشمراني خديجه معاذ",
    "العيال بحفله موضي الشمراني عباره كرينج احتاج اغسل عيوني",
    "والله تجاوز تخيلاتنا موسم الرياض",
    "شكرا هيئه الترفيه شكرا تركي ال الشيخ تصويري لليله النمبر ون محمد رمضان الرياض",
    "لوسمحتوا فيه امكانيه اغير تاريخ حجزي لتذاكر ونترلاند",
    "الاسعار مبالغ فيها جدا والزحمة لا تطاق بصراحة تجربة سيئة",
]


def _chip_label(text: str, limit: int = 34) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ----------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------
TOKENS_PLACEHOLDER = render_notice("The cleaned text and the pieces each model reads will appear here.")


def build_interface() -> gr.Blocks:
    engine = SentimentDemoEngine()
    summary = _load_json(RESULTS_DIR / "summary_report.json")

    # Static facts shown on each card: size and (if results exist) test accuracy.
    info: Dict[str, Dict[str, str]] = {
        key: {"params": f"{engine.param_counts[key] / 1e6:.1f}M parameters"} for key, *_ in MODEL_CARDS
    }
    if summary:
        info["baseline"]["acc"] = f"{summary['baseline_seed42']['accuracy'] * 100:.1f}%"
        info["paper"]["acc"] = f"{summary['paper_marbert_3seed']['accuracy_mean'] * 100:.1f}%"
        info["improved"]["acc"] = f"{summary['improved_marbert_3seed']['accuracy_mean'] * 100:.1f}%"

    def analyze(text: str):
        text = text or ""
        if not text.strip():
            return render_notice("The text box is empty. Write an Arabic tweet or pick an example."), TOKENS_PLACEHOLDER
        if not ARABIC_LETTERS.search(text):
            return (
                render_notice("No Arabic letters found. These models were trained on Arabic tweets, so the result would not mean anything."),
                TOKENS_PLACEHOLDER,
            )
        result = engine.predict(text)
        if result is None:
            return render_notice("Nothing is left of this text after cleaning. Try a longer tweet."), TOKENS_PLACEHOLDER
        return render_models(result, info), render_tokens(result)

    def clear():
        return "", render_empty(), TOKENS_PLACEHOLDER

    blocks_kwargs = {"title": "Arabic Tourism Sentiment: Baseline vs. MARBERT vs. Improved MARBERT"}
    if _STYLE_IN_BLOCKS:
        blocks_kwargs.update(theme=THEME, css=CSS, js=FORCE_DARK_JS)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            '<div class="app-head"><h1>Arabic tourism sentiment</h1>'
            "<p>Write a tweet about Riyadh Season or Saudi tourism. Three models read it and each votes "
            f"Negative, Neutral or Positive. They run live on this computer ({_esc(engine.device)}).</p></div>"
        )

        text_in = gr.Textbox(
            label="Arabic tweet or review",
            placeholder="اكتب تغريدة أو تعليقًا هنا...",
            lines=3,
            max_lines=8,
            rtl=True,
            elem_id="tweet-in",
        )
        with gr.Row():
            run_btn = gr.Button("Compare models", variant="primary", scale=3)
            clear_btn = gr.Button("Clear", scale=1)

        gr.HTML('<div class="ex-title">Or try one of these tweets</div>')
        with gr.Row(elem_classes="chips-row"):
            chips = [gr.Button(_chip_label(t), size="sm", elem_classes="ex-chip") for t in EXAMPLES]

        models_out = gr.HTML(render_empty())
        with gr.Accordion("How the models read this tweet", open=False):
            tokens_out = gr.HTML(TOKENS_PLACEHOLDER)

        outputs = [models_out, tokens_out]
        run_btn.click(analyze, inputs=text_in, outputs=outputs)
        text_in.submit(analyze, inputs=text_in, outputs=outputs)
        clear_btn.click(clear, inputs=None, outputs=[text_in, models_out, tokens_out])
        for btn, example in zip(chips, EXAMPLES):
            btn.click(lambda t=example: t, inputs=None, outputs=text_in).then(
                analyze, inputs=text_in, outputs=outputs
            )

    return demo


if __name__ == "__main__":
    app = build_interface()
    preferred_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    launch_kwargs = {} if _STYLE_IN_BLOCKS else {"theme": THEME, "css": CSS, "js": FORCE_DARK_JS}
    try:
        app.launch(server_name="0.0.0.0", server_port=preferred_port, **launch_kwargs)
    except OSError:
        app.launch(server_name="0.0.0.0", server_port=preferred_port + 1, **launch_kwargs)

