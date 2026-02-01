# Reviews Sentiment Analysis

Классификация тональности отзывов (positive/negative) на датасете IMDB.

## Запуск

```bash
poetry install
poetry run python main.py
```

## Данные

Нужен файл `IMDB Dataset.csv` в корне проекта (колонки `review`, `sentiment`).

## Как устроено

- TF-IDF векторизация текста
- Logistic Regression
- Оценка на тестовой выборке и примеры предсказаний в конце
