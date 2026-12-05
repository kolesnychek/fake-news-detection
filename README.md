# Порівняльний аналіз моделей штучного інтелекту для виявлення фейкових новин

Код до кваліфікаційної (магістерської) роботи.  
Автор: **Колесник Яна Андріївна**, група ПМАм-22, ЛНУ імені Івана Франка, факультет прикладної математики та інформатики.  
Науковий керівник: Шевчук С. П.

## Що робить проєкт

* Готує два набори даних однаковим очищенням (видалення дублікатів і службових префіксів агентств) і стратифікованим поділом 70/15/15 (seed = 42).
* Навчає 5 моделей окремо на українському (UA) та англійському (EN) наборах:
  Logistic Regression, Random Forest, XGBoost (TF-IDF ознаки) і DistilBERT, BERT (багатомовні чекпоінти `distilbert-base-multilingual-cased`, `bert-base-multilingual-cased`).
* Перевіряє кожну модель на своїй мові та крос-мовно: UA→UA, EN→EN, UA→EN, EN→UA.
* Містить консольну програму, яка показує ймовірність фейку для введеної новини від усіх моделей.

## Структура

| Файл | Призначення |
|---|---|
| `data.py` | завантаження, очищення, перевірка на витік даних, поділ 70/15/15 |
| `fake_news_demo.py` | повний експеримент: навчання, оцінювання, збереження результатів |
| `console_demo.py` | консольна перевірка новини всіма моделями (`check_news('UA')` / `check_news('EN')`) |
| `fake_news_demo.ipynb` | ноутбук для запуску в Google Colab |
| `results_all.json` | отримані метрики (accuracy, precision, recall, F1, ROC-AUC, матриці помилок) |
| `data_ua/` | Ukrainian Fake and True News (Kaggle) |
| `data_en/` | сюди потрібно покласти Fake and Real News Dataset (Kaggle) |

## Дані

* **UA:** [Ukrainian Fake and True News](https://www.kaggle.com/datasets/zepopo/ukrainian-fake-and-true-news) — вже лежить у `data_ua/`.
* **EN:** [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) — файли `Fake.csv` і `True.csv` (понад 100 МБ) треба завантажити з Kaggle в `data_en/`.

## Запуск

Найпростіше — у Google Colab з GPU T4: відкрити `fake_news_demo.ipynb` і виконати клітинки по черзі.

Локально:

```bash
pip install -r requirements.txt
python fake_news_demo.py                 # повний експеримент
RUN_TRANSFORMERS=0 python fake_news_demo.py   # лише класичні моделі (без GPU)
```

## Результати (F1, тестова вибірка)

| Модель | UA→UA | EN→EN | UA→EN | EN→UA |
|---|---|---|---|---|
| Logistic Regression | 0,717 | 0,984 | 0,000 | 0,380 |
| Random Forest | 0,773 | 0,978 | 0,000 | 0,381 |
| XGBoost | 0,789 | 0,988 | 0,001 | 0,381 |
| DistilBERT | **0,890** | 0,999 | 0,496 | 0,068 |
| BERT | 0,888 | **1,000** | 0,391 | 0,020 |

Найкраща модель для українських даних — DistilBERT, для англійських — BERT; серед класичних моделей найкраща XGBoost. Крос-мовне перенесення суттєво знижує якість усіх моделей.
