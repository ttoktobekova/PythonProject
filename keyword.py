# -*- coding: utf-8 -*-
"""
Streamlit-приложение «Keyword Extractor» для русского текста.
Python 3.8–3.12, pymorphy3, TF-IDF, облако слов.
"""

import streamlit as st
import pymorphy3                       # совместимый drop-in для pymorphy2
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re
import os

# -------------- однократная загрузка NLTK-ресурсов --------------
@st.cache_resource(show_spinner=False)
def nltk_setup():
    for res in ('punkt', 'stopwords'):
        try:
            nltk.data.find(f'tokenizers/{res}')
        except LookupError:
            nltk.download(res, quiet=True)

nltk_setup()
morph = pymorphy3.MorphAnalyzer()
russian_stop = set(stopwords.words('russian'))

# -------------- вспомогательные функции --------------
def normalize_token(tok: str) -> str:
    """Лемматизация + нижний регистр."""
    return morph.parse(tok)[0].normal_form

def preprocess_text(text: str):
    """Токенизация, очистка, лемматизация, удаление стоп-слов."""
    text = re.sub(r'[^а-яё]', ' ', text.lower())          # только русские буквы
    tokens = word_tokenize(text, language='russian')
    tokens = [normalize_token(t) for t in tokens
              if t not in russian_stop and len(t) > 2]
    return tokens

# -------------- Streamlit UI --------------
st.set_page_config(page_title='Keyword Extractor (RU)', layout='centered')
st.title('🔑 Извлечение ключевых слов из русского текста')
st.markdown('Лемматизация (pymorphy3) + TF-IDF + облако слов.')

DEFAULT_TEXT = ("Искусственный интеллект — это область компьютерных наук, которая изучает способы "
                "создания систем, способных выполнять задачи, требующие человеческого интеллекта. "
                "К таким задачам относятся распознавание речи, визуальное восприятие, принятие решений "
                "и перевод между языками.")

text = st.text_area('Вставьте русский текст:', value=DEFAULT_TEXT, height=220)

c1, c2 = st.columns(2)
with c1:
    top_n = st.slider('Сколько слов показать:', 5, 50, 15)
with c2:
    show_wc = st.checkbox('Показать облако слов', value=True)

if st.button('🔍 Извлечь ключевые слова'):
    if not text.strip():
        st.warning('Текст пуст!')
        st.stop()

    tokens = preprocess_text(text)
    if not tokens:
        st.warning('Не удалось выделить слова!')
        st.stop()

    # простая частота
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    freq_sorted = sorted(freq.items(), key=lambda x: x[1], reverse=True)

    # TF-IDF: режем на чанки, чтобы был «корпус»
    chunk_size = 50
    chunks = [' '.join(tokens[i:i+chunk_size])
              for i in range(0, len(tokens), chunk_size//2)]
    vectorizer = TfidfVectorizer(tokenizer=str.split, lowercase=False)
    try:
        tfidf_matrix = vectorizer.fit_transform(chunks)
        terms = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.sum(axis=0).A1
        tfidf_sorted = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
    except ValueError:
        tfidf_sorted = []

    # -------------- вывод --------------
    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Топ по частоте')
        st.dataframe(freq_sorted[:top_n], column_config={0: 'Слово', 1: 'Частота'})
    with col2:
        st.subheader('Топ по TF-IDF')
        if tfidf_sorted:
            st.dataframe(tfidf_sorted[:top_n], column_config={0: 'Слово', 1: 'TF-IDF'})
        else:
            st.info('TF-IDF не посчитался.')

    if show_wc:
        st.subheader('Облако слов')
        wc = WordCloud(width=700, height=400, background_color='white',
                       colormap='tab10', relative_scaling=0.5,
                       font_path=None).generate_from_frequencies(freq)
        fig, ax = plt.subplots()
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)