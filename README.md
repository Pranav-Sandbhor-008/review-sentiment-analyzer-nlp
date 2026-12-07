# Tonelens - Review Sentiment Analyzer

Paste a customer review and see, in plain language, whether the writer sounds **positive**, **negative** or **mixed**. Built with Flask and a TF-IDF + Naive Bayes model, and deployed on Vercel.

**[Live demo](https://review-sentiment-analyzer-nlp.vercel.app/)**

![Tonelens screenshot](screenshots/demo.png)

## Features

- **Plain-language verdicts:** results like "The writer sounds mostly unhappy" instead of raw numbers.
- **Confidence display:** a sentiment meter plus animated positive and negative percentage bars.
- **Explainable results:** shows the words that pushed the review towards positive or negative.
- **Light and dark theme:** follows your system setting, with a manual toggle that remembers your choice.
- **Interactive extras:** one-click example reviews, live word and character counters, `Ctrl + Enter` shortcut, copyable summary, and a history of your last 8 checks (stored only in your browser).
- **Friendly error handling:** clear messages for empty input, over-long text, or text the model doesn't recognise.
- **JSON API:** a simple `/predict` endpoint you can call from other apps.
- **Responsive and accessible:** works on mobile and desktop, with keyboard focus styles and reduced-motion support.

## Tech stack

| Area | Tools |
| --- | --- |
| Backend | Python, Flask |
| Machine learning | scikit-learn (TF-IDF vectorizer, Multinomial Naive Bayes) |
| Frontend | HTML, CSS, vanilla JavaScript (served from `app.py`) |
| Deployment | Vercel |

## How it works

1. The review text is converted into numbers using a saved **TF-IDF vectorizer** (`vectorizer.pkl`).
2. A saved **Multinomial Naive Bayes** model (`Review_sentiment_analysis.pkl`) predicts the probability of the review being positive or negative.
3. The app turns those probabilities into a readable verdict:
   - Confidence below 60% is shown as **mixed**.
   - Otherwise the review is labelled **positive** or **negative**, with a short explanation.
4. The words that influenced the result most are extracted from the model's learned word weights and shown as chips.

## Project structure

```
.
├── app.py                           # Flask app, API and single-page UI
├── requirements.txt                 # Python dependencies
├── Review_sentiment_analysis.pkl    # Trained Naive Bayes model
├── vectorizer.pkl                   # Fitted TF-IDF vectorizer
├── screenshots/
│   └── demo.png                     # Screenshot used in this README
└── README.md
```

## Run locally

Requires Python 3.9 to 3.13.

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/review-sentiment-analyzer-nlp.git
cd review-sentiment-analyzer-nlp

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the app
python app.py
```

Then open <http://127.0.0.1:5000> in your browser.

> The pickle files were created with **scikit-learn 1.6.1**, so `requirements.txt` pins that exact version. Using a different version may cause errors or change predictions.

## API

### `POST /predict`

Request:

```json
{ "text": "Terrible experience. Arrived broken and customer service was rude." }
```

Response:

```json
{
  "label": "negative",
  "tone": "negative",
  "headline": "This review is negative",
  "summary": "The writer sounds mostly unhappy. The model is 77% confident that this review is negative. ...",
  "positive_pct": 23.4,
  "negative_pct": 76.6,
  "confidence_pct": 76.6,
  "words": {
    "positive": ["experience", "service"],
    "negative": ["terrible", "rude"]
  },
  "word_count": 9
}
```

Example with `curl`:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Great value, works perfectly."}'
```

| Status | Meaning |
| --- | --- |
| `200` | Success |
| `400` | Empty text, or text longer than 5000 characters |
| `422` | None of the words are in the model's vocabulary |

### `GET /health`

Returns `{"status": "ok"}`. Useful for uptime checks.

## Deploy on Vercel

1. Push this repository to GitHub.
2. Go to [vercel.com/new](https://vercel.com/new) and import the repository.
3. Leave the default settings. Vercel detects the Flask `app` in `app.py` automatically.
4. Click **Deploy**.

Make sure `app.py`, `requirements.txt` and both `.pkl` files are in the **root** of the repository.

## Limitations

- The model reads words one at a time, so it can miss **sarcasm** and phrases like "not good".
- Some words may lean positive or negative because of patterns in the training data, not because of their dictionary meaning.
- Results are a helpful signal, not a final judgement.

## Ideas for improvement

- Train on a larger, more balanced dataset to improve accuracy on positive reviews.
- Add bigrams to the vectorizer so phrases like "not good" are understood.
- Support batch analysis from a CSV file.
- Add multi-language support.

## Author

**Pranav Sandbhor**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/pranavsandbhor/)

If you found this project useful, consider giving it a star on GitHub.

## License

This project is licensed under the MIT License.
