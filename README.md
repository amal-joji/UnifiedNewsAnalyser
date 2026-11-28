# Unified News Analyzer

A **Streamlit** web application (`news.py`) that analyzes a news headline across three dimensions:

1. **Category** — Predicts the news category using a pretrained serialized classifier and vectorizer.
2. **Sentiment** — Classifies headline sentiment (with confidence score) using Hugging Face Transformers (`pipeline("sentiment-analysis")`).
3. **Authenticity (Fake / Real)** — Detects whether a headline is likely fake or real using a pretrained TF-IDF vectorizer and classifier.

---

## Repository Structure

```text
UnifiedNewsAnalyser/
├── news.py                  # Main Streamlit application (model loading, predictions, UI)
├── text_utils.py            # Text normalization and stopword utilities
├── tests/
│   └── test_text_utils.py   # Unit tests for clean_text preprocessing
├── CHANGELOG.md
└── requirements.txt
```

---

## How It Works

### 1. Model Loading (`load_models`)
Decorated with `@st.cache_resource` so models are loaded once per session:
- **Category model**: `news_category_model.pkl` and `news_vectorizer.pkl` (loaded via `joblib`).
- **Fake news model**: `fake_news_model.pkl` and `tfidf_vectorizer.pkl` (loaded via `joblib`).
- **Sentiment model**: Hugging Face `transformers.pipeline("sentiment-analysis")`.

If any `.pkl` file is missing from the working directory, `load_models()` catches the error and falls back gracefully—`predict_category` and `predict_fake` return a warning message while sentiment analysis continues to work.

### 2. Text Preprocessing (`clean_text`)
Before passing text to the category and fake-news vectorizers, `clean_text(text)` applies:
- Lowercasing
- URL removal (`https?://...` and `www....`)
- Punctuation removal (`string.punctuation`)
- Removal of tokens containing digits (`\w*\d\w*`)
- English stopword removal using `nltk.corpus.stopwords`

> Note: `predict_sentiment` passes the raw headline directly to the Transformers sentiment pipeline without stripping punctuation or stopwords.

### 3. Prediction Functions
- `predict_category(text)` — Cleans text, transforms with `news_vectorizer.pkl`, and returns the predicted label.
- `predict_fake(text)` — Cleans text, transforms with `tfidf_vectorizer.pkl`, and returns `"🟥 Fake"` when prediction equals `1`, otherwise `"🟩 Real"`.
- `predict_sentiment(text)` — Runs the sentiment pipeline and formats the result as `<Label> (<score>)` (rounded to 3 decimal places).

---

## Prerequisites & Dependencies

The application imports the following third-party libraries in `news.py`:
- `streamlit`
- `transformers` (along with a backend such as `torch`)
- `nltk`
- `joblib`
- `scikit-learn` (for unpickling the pretrained vectorizers/classifiers)

Install the dependencies with:

```bash
pip install streamlit transformers torch nltk joblib scikit-learn
```

### Pretrained Model Files
Place the following `.pkl` files in the same directory as `news.py` for full functionality:
- `news_category_model.pkl`
- `news_vectorizer.pkl`
- `fake_news_model.pkl`
- `tfidf_vectorizer.pkl`

---

## Running the App

```bash
streamlit run news.py
```

Run the unit tests:

```bash
python -m unittest discover -s tests
```

1. Enter a news headline in the text area.
2. Click **Analyze**.
3. View the predicted **Category**, **Sentiment**, and **Authenticity** in the results section.
