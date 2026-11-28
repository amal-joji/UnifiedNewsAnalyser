import joblib
import streamlit as st
from transformers import pipeline

from text_utils import clean_text, get_stopwords

# ------------------------------------------------------------
# 1. Setup
# ------------------------------------------------------------
stop = get_stopwords()

# Load all pretrained models
@st.cache_resource
def load_models():
    models = {}
    try:
        models["cat_model"] = joblib.load("news_category_model.pkl")
        models["cat_vectorizer"] = joblib.load("news_vectorizer.pkl")
    except (FileNotFoundError, OSError):
        models["cat_model"] = models["cat_vectorizer"] = None

    try:
        models["fake_model"] = joblib.load("fake_news_model.pkl")
        models["fake_vectorizer"] = joblib.load("tfidf_vectorizer.pkl")
    except (FileNotFoundError, OSError):
        models["fake_model"] = models["fake_vectorizer"] = None

    models["bert_sentiment"] = pipeline("sentiment-analysis")
    return models

models = load_models()

# ------------------------------------------------------------
# 2. Prediction Functions
# ------------------------------------------------------------
def predict_category(text: str) -> str:
    """Predicts the news category for a headline using the TF-IDF classifier."""
    if not models["cat_model"]:
        return "⚠️ Category model not found"
    cleaned = clean_text(text, stop_words=stop)
    vec = models["cat_vectorizer"].transform([cleaned])
    return str(models["cat_model"].predict(vec)[0])

def predict_fake(text: str) -> str:
    """Predicts whether a headline is likely fake or real."""
    if not models["fake_model"]:
        return "⚠️ Fake news model not found"
    cleaned = clean_text(text, stop_words=stop)
    vec = models["fake_vectorizer"].transform([cleaned])
    pred = models["fake_model"].predict(vec)[0]
    return "🟥 Fake" if pred == 1 else "🟩 Real"

def predict_sentiment(text: str) -> str:
    """Returns formatted sentiment label and confidence score from BERT pipeline."""
    result = models["bert_sentiment"](text)[0]
    label = result["label"].capitalize()
    score = round(result["score"], 3)
    return f"{label} ({score})"

# ------------------------------------------------------------
# 4. Streamlit UI
# ------------------------------------------------------------
st.set_page_config(page_title="News Analyzer", layout="centered")

st.title("Unified News Analyzer")
st.write("Analyze any news headline for **Category**, **Sentiment**, and **Authenticity** (Fake/Real).")

# Text input
headline = st.text_area("📰 Enter News Headline:", height=100, placeholder="e.g. Donald Trump elected President of USA")

if st.button(" Analyze"):
    if headline.strip() == "":
        st.warning("Please enter a news headline.")
    else:
        with st.spinner("Analyzing... please wait ⏳"):
            category = predict_category(headline)
            sentiment = predict_sentiment(headline)
            authenticity = predict_fake(headline)

        st.subheader("✅ Analysis Result")
        st.write(f"**Category:** {category}")
        st.write(f"**Sentiment:** {sentiment}")
        st.write(f"**Authenticity:** {authenticity}")


        st.success(f"""
        📰 **Headline:** {headline}
        - Category: {category}  
        - Sentiment: {sentiment}  
        - Authenticity: {authenticity}
        """)

st.markdown("---")
st.caption("Built with using Streamlit, Logistic Regression & BERT")
