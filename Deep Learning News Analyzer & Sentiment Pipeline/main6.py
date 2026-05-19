import requests
from bs4 import BeautifulSoup
import pandas as pd
import seaborn as sns
import re
import time
import urllib3
import random
import spacy
import os
import nltk
import numpy as np

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras import regularizers
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from tensorflow.keras.utils import to_categorical
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from nltk.tokenize import sent_tokenize

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
import logging

tf.get_logger().setLevel(logging.ERROR)
nltk.download('punkt', quiet=True)
nltk.download('vader_lexicon', quiet=True)

sns.set_theme(style="whitegrid")

try:
    nlp = spacy.load("en_core_web_sm", disable=['parser', 'ner'])
except OSError:
    print("Помилка: Модель spaCy не знайдена! Виконайте в терміналі: python -m spacy download en_core_web_sm")
    exit()

nlp.vocab["not"].is_stop = False
nlp.vocab["no"].is_stop = False
nlp.vocab["never"].is_stop = False
nlp.vocab["none"].is_stop = False
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# =====================================================================
# ---WEB-СКРАПІНГ ТА ЗБЕРЕЖЕННЯ ---
# =====================================================================

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
}

def fetch_html(url):
    try:
        time.sleep(random.uniform(0.5, 1.5))
        response = requests.get(url, headers=HEADERS, timeout=15, verify=False)
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"Помилка завантаження {url}: {e}")
        return None

def get_article_text(url, source):
    html = fetch_html(url)
    if not html: return ""
    soup = BeautifulSoup(html, 'html.parser')

    for tag in soup(['style', 'script', 'nav', 'footer', 'figcaption', 'aside', 'header', 'figure']):
        tag.decompose()

    container = None
    if source == 'The_Guardian':
        container = soup.find('div', {'data-gu-name': 'body'}) or soup.find('article') or soup.find('main')
    elif source == 'NPR':
        container = soup.find('div', id='storytext') or soup.find('div', class_='storytext') or soup.find('article')
    elif source == 'PBS':
        container = soup.find('article') or soup.find(class_='body-text') or soup.find(class_='post-content')

    search_area = container if container else soup
    paragraphs = [p.get_text(strip=True) for p in search_area.find_all('p') if len(p.get_text(strip=True)) > 50]

    return " ".join(paragraphs)[:3500]

def save_to_txt(news_list, source_name):
    if not os.path.exists('news_data'):
        os.makedirs('news_data')
    filepath = f'news_data/{source_name}_news.txt'
    with open(filepath, 'w', encoding='utf-8') as f:
        for i, item in enumerate(news_list, 1):
            f.write(f"--- СТАТТЯ {i} ---\n")
            f.write(f"TITLE: {item['title']}\n")
            f.write(f"URL: {item['link']}\n")
            f.write(f"CONTENT:\n{item['description']}\n\n")
    print(f"[{source_name}] Збережено {len(news_list)} статей у файл {filepath}")

def scrape_guardian(limit=30):
    print(f"Скрапінг The Guardian...")
    news_list = []
    seen_links = set()
    page = 1
    while len(news_list) < limit and page <= 100:
        url = f'https://www.theguardian.com/world?page={page}'
        html = fetch_html(url)
        if not html: break
        soup = BeautifulSoup(html, 'html.parser')
        for a_tag in soup.find_all('a', href=True):
            link = a_tag['href']
            if '/world/' in link and '/video/' not in link and '/audio/' not in link and len(link.split('/')) > 5:
                if link.startswith('/'): link = 'https://www.theguardian.com' + link
                title = a_tag.get('aria-label') or a_tag.get_text(strip=True)
                if title and len(title) > 15 and link not in seen_links:
                    seen_links.add(link)
                    article_text = get_article_text(link, 'The_Guardian')
                    if len(article_text) > 300:
                        news_list.append({'source': 'The_Guardian', 'title': title, 'description': article_text, 'link': link})
            if len(news_list) >= limit: break
        page += 1
    save_to_txt(news_list, 'The_Guardian')
    return news_list

def scrape_npr(limit=400):
    print(f"Скрапінг NPR...")
    sections = [
        'world/', 'politics/', 'national/', 'business/', 'health/',
        'science/', 'technology/', 'environment/', 'economy/',
        'law/', 'media/', 'education/', 'investigations/',
        'climate/', 'space/', 'energy/', 'race/',
        'europe/', 'asia/', 'middle-east/', 'africa/', 'latin-america/',
        'elections/', 'supreme-court/', 'history/', 'religion/',
        'global-health/', 'arts/', 'books/', 'movies/', 'pop-culture/'
    ]
    news_list = []
    seen_links = set()
    for section in sections:
        if len(news_list) >= limit: break
        url = f'https://www.npr.org/sections/{section}'
        html = fetch_html(url)
        if not html: continue
        soup = BeautifulSoup(html, 'html.parser')
        for article in soup.find_all('article', class_='item'):
            title_tag = article.find('h2', class_='title')
            if not title_tag or not title_tag.find('a'): continue
            title = title_tag.get_text(strip=True)
            link = title_tag.find('a').get('href', '')
            if len(title) > 20 and link and link not in seen_links:
                seen_links.add(link)
                article_text = get_article_text(link, 'NPR')
                if len(article_text) > 300:
                    news_list.append({'source': 'NPR', 'title': title, 'description': article_text, 'link': link})
            if len(news_list) >= limit: break
    save_to_txt(news_list, 'NPR')
    return news_list

def scrape_pbs(limit=30):
    print(f"Скрапінг PBS NewsHour...")
    news_list = []
    seen_links = set()
    page = 1
    while len(news_list) < limit and page <= 100:
        url = f'https://www.pbs.org/newshour/latest/page/{page}'
        html = fetch_html(url)
        if not html: break
        soup = BeautifulSoup(html, 'html.parser')
        for a_tag in soup.find_all('a', href=True):
            link = a_tag['href']
            if '/newshour/' in link and len(link) > 40 and not link.endswith('/'):
                title = a_tag.get_text(strip=True)
                if len(title) > 20 and link not in seen_links:
                    seen_links.add(link)
                    if link.startswith('/'): link = 'https://www.pbs.org' + link
                    article_text = get_article_text(link, 'PBS')
                    if len(article_text) > 300:
                        news_list.append({'source': 'PBS', 'title': title, 'description': article_text, 'link': link})
            if len(news_list) >= limit: break
        page += 1
    save_to_txt(news_list, 'PBS')
    return news_list

custom_stop_words = {'npr', 'pbs', 'guardian', 'newshour', 'subscribe', 'newsletter'}

def clean_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


# =====================================================================
# --- 2. ПОРІВНЯЛЬНИЙ АНАЛІЗ З ВИКОРИСТАННЯМ ШНМ (1D CNN) ---
# =====================================================================
def comparative_analysis_cnn(df):
    print("\n" + "=" * 50)
    print("ПОРІВНЯЛЬНИЙ АНАЛІЗ (CNN Text Classification)")
    print("=" * 50)

    max_words = 5000
    max_len = 300

    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['cleaned_text'])
    sequences = tokenizer.texts_to_sequences(df['cleaned_text'])
    X = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

    le = LabelEncoder()
    y = le.fit_transform(df['source'])
    num_classes = len(le.classes_)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=max_words, output_dim=64, input_length=max_len),
        tf.keras.layers.SpatialDropout1D(0.5),

        tf.keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu',
                               kernel_regularizer=regularizers.l2(0.01)),
        tf.keras.layers.GlobalAveragePooling1D(),

        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=4, restore_best_weights=True
    )

    print("Навчання CNN моделі з регуляризацією...")
    history = model.fit(
        X_train, y_train,
        epochs=25,
        batch_size=16,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        verbose=1
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nТочність розпізнавання джерела мережею CNN: {accuracy * 100:.2f}%")
    return model


def news_sentiment_pipeline_nn(df):
    print("\n" + "=" * 60)
    print("3. АНАЛІЗ ТОНАЛЬНОСТІ")
    print("=" * 60)
    sia = SentimentIntensityAnalyzer()
    def get_sentiment_label_by_sentences(text):
        if not isinstance(text, str) or not text.strip():
            return 1  # Neutral
        sentences = sent_tokenize(text)
        if not sentences:
            return 1
        scores = [sia.polarity_scores(s)['compound'] for s in sentences]
        avg_score = sum(scores) / len(scores)
        if avg_score >= 0.05:
            return 2  # Positive
        elif avg_score <= -0.05:
            return 0  # Negative
        else:
            return 1  # Neutral

    df['sentiment_label'] = df['description'].apply(get_sentiment_label_by_sentences)

    print("Новий розподіл класів (після пореченнєвого аналізу):")
    print(df['sentiment_label'].value_counts().sort_index())

    max_words = 5000
    max_len = 500
    embedding_dim = 100

    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(df['cleaned_text'])

    sequences = tokenizer.texts_to_sequences(df['cleaned_text'])
    X = pad_sequences(sequences, maxlen=max_len, padding='pre', truncating='post')

    y = to_categorical(df['sentiment_label'], num_classes=3)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(df['sentiment_label']),
        y=df['sentiment_label']
    )
    clipped_weights = np.clip(class_weights, a_min=None, a_max=3.0)
    class_weight_dict = dict(enumerate(clipped_weights))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df['sentiment_label']
    )

    glove_path = 'glove.6B.100d.txt'
    embeddings_index = {}

    print("\nЗавантаження ваг GloVe")
    if os.path.exists(glove_path):
        with open(glove_path, encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                coefs = np.asarray(values[1:], dtype='float32')
                embeddings_index[word] = coefs
        print(f"Знайдено {len(embeddings_index)} векторів слів у GloVe.")
    else:
        print("Навчання продовжиться без GloVe.")

    word_index = tokenizer.word_index
    num_words = min(max_words, len(word_index) + 1)
    embedding_matrix = np.zeros((num_words, embedding_dim))

    hit_words = 0
    for word, i in word_index.items():
        if i >= max_words:
            continue
        embedding_vector = embeddings_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector
            hit_words += 1

    if len(embeddings_index) > 0:
        print(f"Слів з датасету знайдено в GloVe: {hit_words} з {num_words}")

    print(f"Тренувальна вибірка: {X_train.shape[0]} зразків")
    print(f"Тестова вибірка: {X_test.shape[0]} зразків")

    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(
            input_dim=num_words,
            output_dim=embedding_dim,
            weights=[embedding_matrix] if len(embeddings_index) > 0 else None,
            input_length=max_len,
            trainable=False
        ),
        tf.keras.layers.Masking(mask_value=0),
        tf.keras.layers.SpatialDropout1D(0.2),
        tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True)),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(3, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
    )

    history = model.fit(
        X_train, y_train,
        epochs=25,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        class_weight=class_weight_dict,
        verbose=1
    )

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nТочність: {accuracy * 100:.2f}%")

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    print("\nЗвіт класифікації:")
    print(classification_report(y_true_classes, y_pred_classes, target_names=['Negative', 'Neutral', 'Positive']))

    predictions = model.predict(X, verbose=0)
    df['nn_sentiment_label'] = np.argmax(predictions, axis=1)

    label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    df['nn_sentiment_type'] = df['nn_sentiment_label'].map(label_map)
    stats = df.groupby('source').size().reset_index(name='total')
    sent_counts = df.groupby(['source', 'nn_sentiment_type']).size().unstack(fill_value=0)

    for col in ['Positive', 'Negative', 'Neutral']:
        if col not in sent_counts:
            sent_counts[col] = 0

    stats = stats.set_index('source')
    stats['pos_%'] = (sent_counts['Positive'] / stats['total']) * 100
    stats['neg_%'] = (sent_counts['Negative'] / stats['total']) * 100
    stats['neu_%'] = (sent_counts['Neutral'] / stats['total']) * 100

    return stats, model, history

# =====================================================================
# --- ГОЛОВНИЙ БЛОК ВИКЛИКІВ ---
# =====================================================================
if __name__ == "__main__":
    LIMIT = 400
    csv_path = 'news_data/all_news_merged.csv'
    if os.path.exists(csv_path):
        print(f"Знайдено існуючий файл: {csv_path}. Завантаження збережених даних...")
        df_all = pd.read_csv(csv_path)
        df_all['description'] = df_all['description'].fillna("")

        if 'cleaned_text' not in df_all.columns:
            print("Очищення тексту (spaCy)...")
            df_all['cleaned_text'] = df_all['description'].apply(clean_text)

        print(f"Завантажено {len(df_all)} статей для аналізу.")
    else:
        print("Збережений файл не знайдено. Починаємо web-скрапінг...")

        data_g = scrape_guardian(LIMIT)
        data_n = scrape_npr(LIMIT)
        data_p = scrape_pbs(LIMIT)

        all_news = data_g + data_n + data_p
        df_all = pd.DataFrame(all_news)

        if df_all.empty:
            print("Не вдалося зібрати дані. Перевірте з'єднання.")
            exit()

        min_count = df_all['source'].value_counts().min()
        df_all = df_all.groupby('source').sample(min_count, random_state=42).reset_index(drop=True)

        if not os.path.exists('news_data'):
            os.makedirs('news_data')

        print("Очищення тексту (spaCy)...")
        df_all['cleaned_text'] = df_all['description'].apply(clean_text)

        df_all.to_csv(csv_path, index=False)
        print(f"\nДані збережено у '{csv_path}'. Загалом збалансованих статей для аналізу: {len(df_all)}")

    cnn_model_source = comparative_analysis_cnn(df_all)

    sentiment_stats, rnn_model, rnn_history = news_sentiment_pipeline_nn(df_all)

    print("\n" + "=" * 60)
    print("АНАЛІЗ ТОНАЛЬНОСТІ")
    print("=" * 60)
    for source, row in sentiment_stats.iterrows():
        print(f"{source.upper()}:")
        print(f"  Позитив: {row['pos_%']:.1f}% | Негатив: {row['neg_%']:.1f}% | Нейтрально: {row['neu_%']:.1f}%")
        print("-" * 60)