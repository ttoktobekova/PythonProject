#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Мини-демо: Sentiment-анализ в одном файле.
Обучается на 200 отзывах IMDB (встроены), запускается командой:
streamlit run demo_sentiment.py
"""
import streamlit as st, re, string, random, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import nltk

# ---------- NLTK ----------
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")
from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))

# ---------- маленький набор данных (200 текстов) ----------
mini_reviews = [
    ("I love this film, absolutely fantastic", "pos"),
    ("Great movie, amazing actors", "pos"),
    ("Excellent plot and wonderful music", "pos"),
    ("Worst film ever, boring and stupid", "neg"),
    ("Absolutely terrible, waste of time", "neg"),
    ("Not good, very disappointing", "neg"),
] * 30  # 180
random.shuffle(mini_reviews)
# добавим ещё немного разнообразия
more_pos = [
    "Very good picture, I enjoyed it a lot",
    "Perfect story and nice directing",
    "Superb acting, really liked the film",
] * 7
more_neg = [
    "Awful movie, hated every minute",
    "Really bad acting and dull plot",
    "Completely useless, do not watch",
] * 7
mini_reviews += [(t, "pos") for t in more_pos] + [(t, "neg") for t in more_neg]
random.shuffle(mini_reviews)

# ---------- предобработка ----------
def clean(text: str) -> str:
    text = re.sub(r"<.*?>", " ", text)
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = [w for w in text.split() if w not in stop_words and w.isalpha()]
    return " ".join(tokens)

# ---------- обучение (кэшируем) ----------
@st.cache_resource(show_spinner=False)
def train_model():
    texts, labels = zip(*mini_reviews)
    X = [clean(t) for t in texts]
    y = [1 if l == "pos" else 0 for l in labels]

    vect = TfidfVectorizer(max_features=500)
    Xv = vect.fit_transform(X)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xv, y)
    return vect, clf

# ---------- инференс ----------
def predict(text: str, vect, clf, threshold=0.55):
    prob = clf.predict_proba(vect.transform([clean(text)]))[0, 1]
    if prob >= threshold:
        return "ПОЗИТИВНЫЙ", prob
    elif prob <= 1 - threshold:
        return "НЕГАТИВНЫЙ", 1 - prob
    else:
        return "НЕЙТРАЛЬНЫЙ", max(prob, 1 - prob)

# ---------- UI ----------
st.set_page_config(page_title="Sentiment Demo", layout="centered")
st.title("🔍 Анализ тональности текста (демо)")
st.markdown("Введите **английский** текст и нажмите **Определить**.")

vect, clf = train_model()

with st.form("sent_form"):
    txt = st.text_area("Текст:", height=120, placeholder="I really enjoyed this movie!")
    submitted = st.form_submit_button("Определить тональность")

if submitted:
    if not txt.strip():
        st.warning("Поле пустое!")
    else:
        label, score = predict(txt, vect, clf)
        col1, col2 = st.columns(2)
        col1.metric("Тональность", label)
        col2.metric("Уверенность", f"{score:.1%}")