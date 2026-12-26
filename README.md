# Movie Review Sentiment Analysis

Predicts whether an IMDB movie review is positive or negative, using classic NLP preprocessing and three Naive Bayes models.

## Dataset

IMDB dataset of 50,000 movie reviews, balanced between 25,000 positive and 25,000 negative. The notebook reads it from `IMDB.csv`, which is not included in this repo.

## Pipeline

1. **Label encoding:** positive = 1, negative = 0
2. **Text cleaning:** remove HTML tags and special characters, convert to lowercase
3. **Normalization:** remove English stopwords (NLTK) and apply Snowball stemming
4. **Features:** bag of words with `CountVectorizer` (top 2,000 features)
5. **Split:** 80% train, 20% test (`random_state=9`)
6. **Models:** Gaussian, Multinomial and Bernoulli Naive Bayes
7. **Saving:** the Multinomial and Bernoulli models are saved as `.pkl` files with joblib

## Results

| Model | Accuracy |
|---|---|
| Gaussian Naive Bayes | 74% |
| Multinomial Naive Bayes | 84% |
| **Bernoulli Naive Bayes** | **85%** |

Bernoulli Naive Bayes performed best, likely because whether a word appears matters more here than how often it appears.

## Run it

```bash
pip install -r Requirements jupyter
jupyter notebook Movie_Review_Sentiment_Analysis.ipynb
```

## Tech stack

Python, pandas, NumPy, scikit-learn, NLTK, joblib
