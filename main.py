import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report


# 1. Загружаем данные
df = pd.read_csv("IMDB Dataset.csv")

# 2. Преобразуем метки
df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

X = df["review"]
y = df["sentiment"]

# 3. Делим на train / test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 4. Pipeline: текст → TF-IDF → модель
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=30000
    )),
    ("model", LogisticRegression(
        max_iter=1000
    ))
])


# 5. Обучаем
pipeline.fit(X_train, y_train)

# 6. Проверяем
y_pred = pipeline.predict(X_test)

print(classification_report(y_test, y_pred))


reviews = [
    "This movie was absolutely fantastic! Best film I have seen in years.",
    "Terrible waste of time. Boring plot and awful acting.",
    "Loved every minute of it. Highly recommend to everyone.",
    "One of the worst movies ever made. Do not watch.",
    "Brilliant performance by the cast. A true masterpiece.",
    "Complete garbage. I want my money back.",
    "What time does the train to Boston leave?",
    "Remind me to call John at 6 PM.",
]


preds = pipeline.predict(reviews)

for text, pred in zip(reviews, preds):
    print("POSITIVE" if pred == 1 else "NEGATIVE", "—", text)
