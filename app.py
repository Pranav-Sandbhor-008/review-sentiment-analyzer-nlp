import os
import pickle

import numpy as np
from flask import Flask, Response, jsonify, request
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# --------------------------------------------------------------------------
# Load the model + vectorizer once, when the serverless function starts.
# Both .pkl files must sit in the same folder as this app.py file.
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_pickle(filename):
    with open(os.path.join(BASE_DIR, filename), "rb") as f:
        return pickle.load(f)


model = load_pickle("Review_sentiment_analysis.pkl")
vectorizer = load_pickle("vectorizer.pkl")

FEATURE_NAMES = vectorizer.get_feature_names_out()
CLASSES = [str(c).lower() for c in model.classes_]
POS_IDX = CLASSES.index("positive")
NEG_IDX = CLASSES.index("negative")

# How strongly each word pushes a review towards "positive" (+) or "negative" (-)
WORD_LEAN = model.feature_log_prob_[POS_IDX] - model.feature_log_prob_[NEG_IDX]

MAX_CHARS = 5000

app = Flask(__name__)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def join_words(words):
    quoted = [f"\u201c{w}\u201d" for w in words]
    if len(quoted) <= 1:
        return "".join(quoted)
    return ", ".join(quoted[:-1]) + " and " + quoted[-1]


def analyze_text(text):
    X = vectorizer.transform([text])

    if X.nnz == 0:
        return None

    proba = model.predict_proba(X)[0]
    pos = float(proba[POS_IDX])
    neg = float(proba[NEG_IDX])
    confidence = max(pos, neg)

    # Which words mattered most?
    idx = X.indices
    contrib = X.data * WORD_LEAN[idx]
    order = np.argsort(-np.abs(contrib))

    pos_words, neg_words = [], []
    for i in order:
        word = str(FEATURE_NAMES[idx[i]])
        if word in ENGLISH_STOP_WORDS:
            continue  # skip filler words like "the", "and", "was" in the display
        if contrib[i] > 0 and len(pos_words) < 6:
            pos_words.append(word)
        elif contrib[i] < 0 and len(neg_words) < 6:
            neg_words.append(word)

    # Turn the numbers into a human verdict
    if confidence < 0.60:
        tone = "mixed"
        headline = "This review feels mixed"
        summary = (
            f"There are both good and bad signals here, so the model can\u2019t pick a side "
            f"with confidence ({pos * 100:.0f}% positive vs {neg * 100:.0f}% negative). "
            f"The writer may be undecided, or the review may cover pros and cons."
        )
        emoji = "\U0001F610"
    else:
        tone = "positive" if pos >= neg else "negative"
        if tone == "positive":
            emoji = "\U0001F60A" if confidence >= 0.75 else "\U0001F642"
            feel = (
                "clearly happy" if confidence >= 0.90
                else "mostly happy" if confidence >= 0.75
                else "slightly happy"
            )
            headline = "This review is positive"
            lead, lead_words = pos_words, pos_words
            against = neg_words
        else:
            emoji = "\U0001F61E" if confidence >= 0.75 else "\U0001F615"
            feel = (
                "clearly unhappy" if confidence >= 0.90
                else "mostly unhappy" if confidence >= 0.75
                else "slightly unhappy"
            )
            headline = "This review is negative"
            lead, lead_words = neg_words, neg_words
            against = pos_words

        summary = (
            f"The writer sounds {feel}. The model is {confidence * 100:.0f}% confident "
            f"that this review is {tone}."
        )
        if lead_words:
            summary += f" Words like {join_words(lead_words[:3])} pulled it in that direction."
        if against:
            summary += (
                f" A few words ({join_words(against[:2])}) leaned the other way, "
                f"but not enough to change the result."
            )

    return {
        "label": "positive" if pos >= neg else "negative",
        "tone": tone,
        "emoji": emoji,
        "headline": headline,
        "summary": summary,
        "positive_pct": round(pos * 100, 1),
        "negative_pct": round(neg * 100, 1),
        "confidence_pct": round(confidence * 100, 1),
        "words": {"positive": pos_words, "negative": neg_words},
        "word_count": len(text.split()),
    }


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def home():
    return Response(PAGE_HTML, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify(error="Write or paste a review first."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"That review is too long. Please keep it under {MAX_CHARS} characters."), 400

    result = analyze_text(text)
    if result is None:
        return jsonify(
            error="None of these words are in the model\u2019s vocabulary. Try writing a few more words about the product or service."
        ), 422

    return jsonify(result)


@app.route("/health")
def health():
    return jsonify(status="ok")


# --------------------------------------------------------------------------
# Front-end (single page, light + dark theme)
# --------------------------------------------------------------------------
PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tonelens - Review sentiment checker</title>
<meta name="description" content="Paste a customer review and see in plain language whether it sounds positive, negative or mixed.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Instrument+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<script>
(function () {
  var t = null;
  try { t = localStorage.getItem('theme'); } catch (e) {}
  if (!t) t = window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', t);
})();
</script>
<style>
:root {
  --bg: #F1F5EE;
  --panel: #FAFCF7;
  --panel-2: #F4F8F1;
  --ink: #2A3739;
  --muted: #69797B;
  --line: #DCE5D9;
  --pos: #A9DDC2;
  --pos-ink: #2E6B50;
  --neg: #F2B9B6;
  --neg-ink: #98484A;
  --mid: #F4E3A6;
  --mid-ink: #7A6320;
  --accent: #A7D6D1;
  --accent-ink: #25585A;
  --focus: #6FB8B1;
  --shadow: 0 1px 2px rgba(42, 55, 57, .05), 0 12px 32px -14px rgba(42, 55, 57, .18);
  --display: 'Bricolage Grotesque', 'Segoe UI', system-ui, sans-serif;
  --body: 'Instrument Sans', 'Segoe UI', system-ui, sans-serif;
}
[data-theme="dark"] {
  --bg: #161C1F;
  --panel: #1E2629;
  --panel-2: #192124;
  --ink: #E5EDE8;
  --muted: #94A5A6;
  --line: #2C383D;
  --pos: #6DB391;
  --pos-ink: #A8E0C5;
  --neg: #D78789;
  --neg-ink: #F3B4B6;
  --mid: #D6BF7B;
  --mid-ink: #EBD998;
  --accent: #86C0BB;
  --accent-ink: #BDE6E2;
  --focus: #86C0BB;
  --shadow: 0 1px 2px rgba(0, 0, 0, .3), 0 14px 34px -14px rgba(0, 0, 0, .55);
}

* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--body);
  line-height: 1.55;
  transition: background .3s ease, color .3s ease;
}
button, textarea { font: inherit; color: inherit; }
:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }

.wrap { max-width: 1080px; margin: 0 auto; padding: 22px 20px 56px; }

/* Header */
header { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 6px 0 30px; }
.brand { display: flex; align-items: center; gap: 12px; font-family: var(--display); font-weight: 700; font-size: 1.25rem; letter-spacing: -.01em; }
.brand-mark { width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center; background: var(--accent); color: var(--accent-ink); }
.theme-btn {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 9px 14px; border-radius: 999px; cursor: pointer;
  background: var(--panel); border: 1px solid var(--line); box-shadow: var(--shadow);
  transition: transform .15s ease, background .3s ease;
}
.theme-btn:hover { transform: translateY(-1px); }
.theme-btn svg { width: 18px; height: 18px; }
.theme-btn .sun { display: none; }
[data-theme="dark"] .theme-btn .sun { display: block; }
[data-theme="dark"] .theme-btn .moon { display: none; }

.intro h1 {
  font-family: var(--display); font-weight: 700;
  font-size: clamp(2rem, 5.4vw, 3.4rem); line-height: 1.05; letter-spacing: -.025em;
  margin: 0 0 14px; max-width: 14ch;
}
.intro p { margin: 0 0 30px; color: var(--muted); font-size: 1.08rem; max-width: 56ch; }

/* Layout */
.grid { display: grid; grid-template-columns: 1.05fr .95fr; gap: 22px; align-items: start; }
@media (max-width: 880px) { .grid { grid-template-columns: 1fr; } }

.panel {
  background: var(--panel); border: 1px solid var(--line); border-radius: 22px;
  padding: 22px; box-shadow: var(--shadow); transition: background .3s ease, border-color .3s ease;
}
.panel h2 { font-family: var(--display); font-size: 1.15rem; margin: 0 0 14px; letter-spacing: -.01em; }

/* Composer */
textarea {
  width: 100%; min-height: 210px; resize: vertical;
  background: var(--panel-2); border: 1.5px solid var(--line); border-radius: 16px;
  padding: 16px; line-height: 1.6; transition: border-color .2s ease, background .3s ease;
}
textarea::placeholder { color: var(--muted); opacity: .8; }
textarea:focus { outline: none; border-color: var(--focus); box-shadow: 0 0 0 4px color-mix(in srgb, var(--focus) 22%, transparent); }

.counts { display: flex; justify-content: space-between; gap: 12px; margin: 10px 2px 0; font-size: .86rem; color: var(--muted); }
.counts .over { color: var(--neg-ink); font-weight: 600; }

.actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 16px; }
.btn {
  border: 0; border-radius: 14px; padding: 12px 20px; cursor: pointer; font-weight: 600;
  transition: transform .15s ease, filter .2s ease, background .3s ease;
}
.btn:active { transform: scale(.98); }
.btn-primary { background: var(--accent); color: var(--accent-ink); display: inline-flex; align-items: center; gap: 10px; }
.btn-primary:hover { filter: brightness(1.05); transform: translateY(-1px); }
.btn-primary[disabled] { opacity: .75; cursor: progress; }
.btn-ghost { background: transparent; border: 1px solid var(--line); color: var(--muted); }
.btn-ghost:hover { color: var(--ink); background: var(--panel-2); }
.hint { margin-left: auto; font-size: .84rem; color: var(--muted); }
kbd { font-family: inherit; font-size: .78rem; padding: 2px 7px; border-radius: 7px; background: var(--panel-2); border: 1px solid var(--line); }
@media (max-width: 520px) { .hint { display: none; } }

.spinner { width: 16px; height: 16px; border-radius: 50%; border: 2.5px solid currentColor; border-right-color: transparent; animation: spin .7s linear infinite; display: none; }
.loading .spinner { display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }

.examples { margin-top: 22px; padding-top: 18px; border-top: 1px dashed var(--line); }
.examples p { margin: 0 0 10px; font-size: .9rem; color: var(--muted); }
.chip-row { display: flex; flex-wrap: wrap; gap: 8px; }
.ex-chip {
  border: 1px solid var(--line); background: var(--panel-2); border-radius: 999px;
  padding: 7px 13px; font-size: .88rem; cursor: pointer; transition: transform .15s ease, border-color .2s ease;
}
.ex-chip:hover { transform: translateY(-1px); border-color: var(--focus); }

/* Result */
.empty { text-align: left; color: var(--muted); }
.empty strong { display: block; color: var(--ink); font-family: var(--display); font-size: 1.15rem; margin-bottom: 6px; }
.empty ul { margin: 14px 0 0; padding-left: 18px; }
.empty li { margin-bottom: 6px; }

.result[hidden], .empty[hidden], .error[hidden] { display: none; }
.verdict { display: flex; gap: 16px; align-items: center; padding: 16px; border-radius: 18px; margin-bottom: 16px; }
.result[data-tone="positive"] .verdict { background: color-mix(in srgb, var(--pos) 26%, transparent); }
.result[data-tone="negative"] .verdict { background: color-mix(in srgb, var(--neg) 26%, transparent); }
.result[data-tone="mixed"] .verdict { background: color-mix(in srgb, var(--mid) 26%, transparent); }
.face { font-size: 2.1rem; width: 62px; height: 62px; flex: none; display: grid; place-items: center; border-radius: 50%; background: var(--panel); }
.verdict h3 { margin: 0; font-family: var(--display); font-size: 1.45rem; letter-spacing: -.015em; line-height: 1.15; }
.result[data-tone="positive"] h3 { color: var(--pos-ink); }
.result[data-tone="negative"] h3 { color: var(--neg-ink); }
.result[data-tone="mixed"] h3 { color: var(--mid-ink); }
.verdict .conf { color: var(--muted); font-size: .9rem; margin-top: 2px; }
.summary { margin: 0 0 20px; line-height: 1.65; }

.meter { margin-bottom: 20px; }
.meter-track {
  position: relative; height: 14px; border-radius: 999px;
  background: linear-gradient(90deg, var(--neg), var(--mid) 50%, var(--pos));
}
.meter-dot {
  position: absolute; top: 50%; left: 50%; width: 26px; height: 26px; border-radius: 50%;
  background: var(--panel); border: 4px solid var(--ink); transform: translate(-50%, -50%);
  transition: left .9s cubic-bezier(.2, .9, .25, 1.05);
}
.meter-ends { display: flex; justify-content: space-between; margin-top: 10px; font-size: .84rem; color: var(--muted); }

.bars { display: grid; gap: 12px; margin-bottom: 20px; }
.bar-row { display: grid; grid-template-columns: 74px 1fr 56px; align-items: center; gap: 12px; font-size: .92rem; }
.bar-bg { height: 10px; border-radius: 999px; background: var(--panel-2); border: 1px solid var(--line); overflow: hidden; }
.bar-fill { height: 100%; width: 0; border-radius: 999px; transition: width .9s cubic-bezier(.2, .9, .25, 1); }
.bar-fill.pos { background: var(--pos); }
.bar-fill.neg { background: var(--neg); }
.bar-val { text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }

.words h4 { margin: 0 0 8px; font-size: .95rem; font-family: var(--display); }
.word-group { margin-bottom: 14px; }
.word-group small { display: block; color: var(--muted); margin-bottom: 8px; }
.w-chip { padding: 5px 12px; border-radius: 999px; font-size: .88rem; font-weight: 500; }
.w-chip.pos { background: color-mix(in srgb, var(--pos) 30%, transparent); color: var(--pos-ink); }
.w-chip.neg { background: color-mix(in srgb, var(--neg) 30%, transparent); color: var(--neg-ink); }
.none-note { color: var(--muted); font-size: .88rem; }

.result-actions { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 8px; }
.error { padding: 14px 16px; border-radius: 14px; margin-top: 14px; background: color-mix(in srgb, var(--neg) 24%, transparent); color: var(--neg-ink); font-weight: 500; }

/* History */
.history { margin-top: 22px; }
.history-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
.history-head h2 { margin: 0; }
.tally { display: flex; gap: 8px; flex-wrap: wrap; font-size: .86rem; }
.tally span { padding: 5px 12px; border-radius: 999px; font-weight: 500; }
.tally .p { background: color-mix(in srgb, var(--pos) 30%, transparent); color: var(--pos-ink); }
.tally .m { background: color-mix(in srgb, var(--mid) 30%, transparent); color: var(--mid-ink); }
.tally .n { background: color-mix(in srgb, var(--neg) 30%, transparent); color: var(--neg-ink); }
.h-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }
.h-item {
  width: 100%; display: grid; grid-template-columns: 12px 1fr auto; gap: 12px; align-items: center; text-align: left;
  background: var(--panel-2); border: 1px solid var(--line); border-radius: 14px; padding: 11px 14px; cursor: pointer;
  transition: border-color .2s ease, transform .15s ease;
}
.h-item:hover { border-color: var(--focus); transform: translateY(-1px); }
.dot { width: 12px; height: 12px; border-radius: 50%; }
.dot.positive { background: var(--pos); }
.dot.negative { background: var(--neg); }
.dot.mixed { background: var(--mid); }
.h-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.h-meta { font-size: .84rem; color: var(--muted); white-space: nowrap; }
.h-empty { color: var(--muted); margin: 0; }

details.how { margin-top: 22px; background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 16px 20px; }
details.how summary { cursor: pointer; font-family: var(--display); font-weight: 600; }
details.how p { color: var(--muted); margin: 12px 0 0; max-width: 70ch; }

.toast {
  position: fixed; left: 50%; bottom: 26px; transform: translate(-50%, 20px); opacity: 0; pointer-events: none;
  background: var(--ink); color: var(--bg); padding: 11px 18px; border-radius: 999px; font-weight: 500; font-size: .92rem;
  transition: opacity .25s ease, transform .25s ease;
}
.toast.show { opacity: 1; transform: translate(-50%, 0); }

footer { margin-top: 34px; text-align: center; color: var(--muted); font-size: .86rem; }

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <span class="brand-mark" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/><path d="M9 11.5c.6 1.2 1.7 1.8 3 1.8s2.4-.6 3-1.8"/></svg>
      </span>
      Tonelens
    </div>
    <button class="theme-btn" id="themeBtn" type="button" aria-label="Switch between light and dark theme">
      <svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
      <svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
      <span id="themeLabel">Dark mode</span>
    </button>
  </header>

  <section class="intro">
    <h1>Paste a review. See how it feels.</h1>
    <p>Tonelens reads a customer review and tells you, in plain words, whether the writer sounds happy, unhappy or somewhere in between.</p>
  </section>

  <main class="grid">
    <section class="panel" aria-labelledby="composeTitle">
      <h2 id="composeTitle">Your review</h2>
      <textarea id="review" placeholder="Example: The delivery was quick and the quality is excellent, I would happily order again." maxlength="6000" aria-describedby="counts"></textarea>
      <div class="counts" id="counts">
        <span id="wordCount">0 words</span>
        <span id="charCount">0 / 5000 characters</span>
      </div>
      <div class="actions">
        <button class="btn btn-primary" id="analyzeBtn" type="button">
          <span class="spinner" aria-hidden="true"></span>
          <span id="analyzeLabel">Analyze review</span>
        </button>
        <button class="btn btn-ghost" id="clearBtn" type="button">Clear</button>
        <span class="hint"><kbd>Ctrl</kbd> + <kbd>Enter</kbd> to analyze</span>
      </div>
      <div class="examples">
        <p>No review handy? Try one of these.</p>
        <div class="chip-row" id="examples"></div>
      </div>
    </section>

    <section class="panel" aria-live="polite" aria-labelledby="resultTitle">
      <h2 id="resultTitle">Result</h2>

      <div class="empty" id="empty">
        <strong>Your result will show up here</strong>
        Write or paste a review on the left, then press Analyze review.
        <ul>
          <li>You get a plain-language verdict</li>
          <li>You see how sure the model is</li>
          <li>You see which words shaped the verdict</li>
        </ul>
      </div>

      <div class="error" id="error" role="alert" hidden></div>

      <div class="result" id="result" data-tone="positive" hidden>
        <div class="verdict">
          <div class="face" id="face">&#128522;</div>
          <div>
            <h3 id="headline"></h3>
            <div class="conf" id="conf"></div>
          </div>
        </div>
        <p class="summary" id="summary"></p>

        <div class="meter" aria-label="Sentiment meter">
          <div class="meter-track"><div class="meter-dot" id="dot"></div></div>
          <div class="meter-ends"><span>Negative</span><span>Mixed</span><span>Positive</span></div>
        </div>

        <div class="bars">
          <div class="bar-row"><span>Positive</span><div class="bar-bg"><div class="bar-fill pos" id="barPos"></div></div><span class="bar-val" id="valPos">0%</span></div>
          <div class="bar-row"><span>Negative</span><div class="bar-bg"><div class="bar-fill neg" id="barNeg"></div></div><span class="bar-val" id="valNeg">0%</span></div>
        </div>

        <div class="words">
          <h4>Words that shaped this verdict</h4>
          <div class="word-group">
            <small>Pushed towards positive, based on patterns in the training reviews</small>
            <div class="chip-row" id="posWords"></div>
          </div>
          <div class="word-group">
            <small>Pushed towards negative, based on patterns in the training reviews</small>
            <div class="chip-row" id="negWords"></div>
          </div>
        </div>

        <div class="result-actions">
          <button class="btn btn-ghost" id="copyBtn" type="button">Copy summary</button>
          <button class="btn btn-ghost" id="againBtn" type="button">Check another review</button>
        </div>
      </div>
    </section>
  </main>

  <section class="panel history" aria-labelledby="histTitle">
    <div class="history-head">
      <h2 id="histTitle">Recent checks</h2>
      <div class="tally" id="tally"></div>
      <button class="btn btn-ghost" id="clearHistory" type="button">Clear history</button>
    </div>
    <ul class="h-list" id="historyList"></ul>
  </section>

  <details class="how">
    <summary>How does this work, and what can it get wrong?</summary>
    <p>Your review is turned into numbers based on which words it uses and how rare they are. A Naive Bayes model, trained on past reviews, then compares those words with the ones it has seen in happy and unhappy reviews. Because it reads words one at a time, it can miss sarcasm and phrases like &ldquo;not good&rdquo;. Treat the result as a helpful signal, not a final judgement.</p>
  </details>

  <footer>Your recent checks are stored only in this browser.</footer>
</div>

<div class="toast" id="toast" role="status"></div>

<script>
(function () {
  var $ = function (s) { return document.querySelector(s); };
  var MAX = 5000;
  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var review = $('#review'), analyzeBtn = $('#analyzeBtn');
  var lastSummary = '';

  var EXAMPLES = [
    { name: 'Happy customer', text: 'Absolutely love this product! The quality is excellent, delivery was fast and the support team was friendly. Totally worth the price and I would happily buy again.' },
    { name: 'Unhappy customer', text: 'Terrible experience. The item arrived broken, the customer service was rude and I am still waiting for a refund. Complete waste of money, I would not recommend it.' },
    { name: 'Mixed feelings', text: 'The design looks nice and the battery lasts long, but the app keeps crashing and setup was confusing. Decent product, though it needs some improvement.' },
    { name: 'Short and sweet', text: 'Great value, works perfectly.' }
  ];

  /* ---------- Theme ---------- */
  function applyTheme(t) {
    document.documentElement.setAttribute('data-theme', t);
    $('#themeLabel').textContent = t === 'dark' ? 'Light mode' : 'Dark mode';
    try { localStorage.setItem('theme', t); } catch (e) {}
  }
  $('#themeLabel').textContent = document.documentElement.getAttribute('data-theme') === 'dark' ? 'Light mode' : 'Dark mode';
  $('#themeBtn').addEventListener('click', function () {
    applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
  });

  /* ---------- Toast ---------- */
  var toastTimer;
  function toast(msg) {
    var t = $('#toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { t.classList.remove('show'); }, 1900);
  }

  /* ---------- Counters ---------- */
  function updateCounts() {
    var v = review.value;
    var words = v.trim() ? v.trim().split(/\s+/).length : 0;
    $('#wordCount').textContent = words + (words === 1 ? ' word' : ' words');
    var c = $('#charCount');
    c.textContent = v.length + ' / ' + MAX + ' characters';
    c.className = v.length > MAX ? 'over' : '';
  }
  review.addEventListener('input', updateCounts);

  /* ---------- Examples ---------- */
  EXAMPLES.forEach(function (ex) {
    var b = document.createElement('button');
    b.type = 'button';
    b.className = 'ex-chip';
    b.textContent = ex.name;
    b.addEventListener('click', function () {
      review.value = ex.text;
      updateCounts();
      analyze();
    });
    $('#examples').appendChild(b);
  });

  /* ---------- History ---------- */
  var history = [];
  try { history = JSON.parse(localStorage.getItem('history') || '[]'); } catch (e) { history = []; }
  if (!Array.isArray(history)) history = [];

  function saveHistory() {
    try { localStorage.setItem('history', JSON.stringify(history.slice(0, 8))); } catch (e) {}
  }

  function renderHistory() {
    var list = $('#historyList');
    list.innerHTML = '';
    var tally = { positive: 0, mixed: 0, negative: 0 };
    history.forEach(function (h) { if (tally[h.tone] !== undefined) tally[h.tone]++; });

    var t = $('#tally');
    t.innerHTML = '';
    [['p', tally.positive + ' positive'], ['m', tally.mixed + ' mixed'], ['n', tally.negative + ' negative']].forEach(function (x) {
      var s = document.createElement('span');
      s.className = x[0];
      s.textContent = x[1];
      t.appendChild(s);
    });
    $('#clearHistory').style.display = history.length ? '' : 'none';

    if (!history.length) {
      var p = document.createElement('p');
      p.className = 'h-empty';
      p.textContent = 'Nothing here yet. Analyze a review and it will be saved for quick access.';
      list.appendChild(p);
      return;
    }

    history.slice(0, 8).forEach(function (h) {
      var li = document.createElement('li');
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'h-item';
      b.title = 'Load this review again';

      var dot = document.createElement('span');
      dot.className = 'dot ' + h.tone;
      var tx = document.createElement('span');
      tx.className = 'h-text';
      tx.textContent = h.text;
      var meta = document.createElement('span');
      meta.className = 'h-meta';
      meta.textContent = h.tone + ' (' + h.confidence + '%)';

      b.appendChild(dot); b.appendChild(tx); b.appendChild(meta);
      b.addEventListener('click', function () {
        review.value = h.text;
        updateCounts();
        analyze();
        window.scrollTo({ top: 0, behavior: reduceMotion ? 'auto' : 'smooth' });
      });
      li.appendChild(b);
      list.appendChild(li);
    });
  }

  $('#clearHistory').addEventListener('click', function () {
    history = [];
    saveHistory();
    renderHistory();
    toast('History cleared');
  });

  /* ---------- Render result ---------- */
  function countUp(el, to) {
    if (reduceMotion) { el.textContent = to.toFixed(1) + '%'; return; }
    var start = performance.now(), dur = 800;
    function step(now) {
      var p = Math.min(1, (now - start) / dur);
      el.textContent = (to * (1 - Math.pow(1 - p, 3))).toFixed(1) + '%';
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  function fillChips(container, words, cls) {
    container.innerHTML = '';
    if (!words.length) {
      var n = document.createElement('span');
      n.className = 'none-note';
      n.textContent = 'No strong words in this direction.';
      container.appendChild(n);
      return;
    }
    words.forEach(function (w) {
      var s = document.createElement('span');
      s.className = 'w-chip ' + cls;
      s.textContent = w;
      container.appendChild(s);
    });
  }

  function showError(msg) {
    $('#result').hidden = true;
    $('#empty').hidden = true;
    var e = $('#error');
    e.textContent = msg;
    e.hidden = false;
  }

  function render(d, text) {
    $('#error').hidden = true;
    $('#empty').hidden = true;
    var r = $('#result');
    r.hidden = false;
    r.setAttribute('data-tone', d.tone);

    $('#face').textContent = d.emoji;
    $('#headline').textContent = d.headline;
    $('#conf').textContent = d.tone === 'mixed'
      ? 'Close call between the two sides'
      : 'Model confidence: ' + d.confidence_pct.toFixed(1) + '%';
    $('#summary').textContent = d.summary;

    var dot = $('#dot');
    dot.style.left = '50%';
    var target = Math.min(96, Math.max(4, d.positive_pct)) + '%';
    requestAnimationFrame(function () { requestAnimationFrame(function () { dot.style.left = target; }); });

    $('#barPos').style.width = '0%';
    $('#barNeg').style.width = '0%';
    requestAnimationFrame(function () { requestAnimationFrame(function () {
      $('#barPos').style.width = d.positive_pct + '%';
      $('#barNeg').style.width = d.negative_pct + '%';
    }); });
    countUp($('#valPos'), d.positive_pct);
    countUp($('#valNeg'), d.negative_pct);

    fillChips($('#posWords'), d.words.positive, 'pos');
    fillChips($('#negWords'), d.words.negative, 'neg');

    lastSummary = d.headline + '. ' + d.summary;

    history = history.filter(function (h) { return h.text !== text; });
    history.unshift({ text: text, tone: d.tone, confidence: Math.round(d.confidence_pct) });
    history = history.slice(0, 8);
    saveHistory();
    renderHistory();
  }

  /* ---------- Analyze ---------- */
  function setLoading(on) {
    analyzeBtn.disabled = on;
    analyzeBtn.classList.toggle('loading', on);
    $('#analyzeLabel').textContent = on ? 'Reading review...' : 'Analyze review';
  }

  async function analyze() {
    var text = review.value.trim();
    if (!text) { showError('Write or paste a review first, then press Analyze review.'); review.focus(); return; }
    if (text.length > MAX) { showError('That review is too long. Please keep it under ' + MAX + ' characters.'); return; }

    setLoading(true);
    try {
      var res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text })
      });
      var data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Something went wrong. Please try again.');
      render(data, text);
    } catch (err) {
      showError(err.message || 'Could not reach the server. Check your connection and try again.');
    } finally {
      setLoading(false);
    }
  }

  analyzeBtn.addEventListener('click', analyze);
  review.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); analyze(); }
  });

  $('#clearBtn').addEventListener('click', function () {
    review.value = '';
    updateCounts();
    $('#result').hidden = true;
    $('#error').hidden = true;
    $('#empty').hidden = false;
    review.focus();
  });

  $('#againBtn').addEventListener('click', function () {
    review.value = '';
    updateCounts();
    review.focus();
    window.scrollTo({ top: 0, behavior: reduceMotion ? 'auto' : 'smooth' });
  });

  $('#copyBtn').addEventListener('click', function () {
    if (!lastSummary) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(lastSummary).then(function () { toast('Summary copied'); }, function () { toast('Could not copy'); });
    } else {
      toast('Copy is not supported in this browser');
    }
  });

  updateCounts();
  renderHistory();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(debug=True)
