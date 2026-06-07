# Fake Review Fraud Detection

NLP-based ML project to detect fake product reviews.

## Dataset
Kaggle - Fake Reviews Dataset (mexwell)
Amazon-style product reviews labelled as genuine or fake.

## Approach
- Feature engineering: review length, word count, exclamation count, capital ratio
- TF-IDF vectorization with bigrams (1,2 ngrams) — top 5000 features
- Trained Logistic Regression and Random Forest inside sklearn Pipeline
- Evaluated using Precision, Recall, F1-Score, ROC-AUC

## How to Run
pip install -r requirements.txt
python model.py    # train model
python app.py      # launch UI at localhost:7860

## Project Structure
fake-review-fraud/
├── model.py          # training pipeline
├── app.py            # gradio UI
├── requirements.txt
└── README.md

## Tech Stack
Python | Scikit-learn | TF-IDF | Random Forest | NLP | Gradio | NLTK | Pandas

## Key Concepts Demonstrated
- NLP text preprocessing with TF-IDF and bigrams
- sklearn Pipeline for clean ML workflows
- Two-model comparison with confidence scores
- End-to-end pipeline from raw text to deployed UI