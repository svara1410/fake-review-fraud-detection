import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline

nltk.download("stopwords")

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv("fake reviews dataset.csv")
print("Shape:", df.shape)
print(df.head())
print("\nColumns:", df.columns.tolist())
print("\nLabel distribution:\n", df["label"].value_counts())

# ── 2. Standardise columns ────────────────────────────────────────────────────
# Dataset has 'text_' for review text and 'label' for OR=fake, CG=real
df = df.rename(columns={"text_": "text"})
df = df.dropna(subset=["text", "label"])
df["label_binary"] = (df["label"] == "OR").astype(int)  # 1=fake, 0=real

print("\nFake reviews:", df["label_binary"].sum())
print("Real reviews:", (df["label_binary"] == 0).sum())

# ── 3. Feature engineering ────────────────────────────────────────────────────
df["review_length"]    = df["text"].apply(len)
df["word_count"]       = df["text"].apply(lambda x: len(x.split()))
df["avg_word_length"]  = df["text"].apply(
    lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0
)
df["exclamation_count"] = df["text"].apply(lambda x: x.count("!"))
df["capital_ratio"]    = df["text"].apply(
    lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)
)

print("\nFeature stats:")
print(df[["review_length","word_count","avg_word_length"]].describe())

# ── 4. Train-test split ───────────────────────────────────────────────────────
X_text = df["text"]
y      = df["label_binary"]

X_train, X_test, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")

# ── 5. TF-IDF + Logistic Regression pipeline ─────────────────────────────────
print("\nTraining Logistic Regression...")
lr_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])
lr_pipeline.fit(X_train, y_train)
lr_pred = lr_pipeline.predict(X_test)
print("── Logistic Regression ──")
print(classification_report(y_test, lr_pred, target_names=["Real","Fake"]))
print("ROC-AUC:", round(roc_auc_score(y_test, lr_pipeline.predict_proba(X_test)[:,1]), 4))

# ── 6. TF-IDF + Random Forest pipeline ───────────────────────────────────────
print("\nTraining Random Forest...")
rf_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("clf", RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1))
])
rf_pipeline.fit(X_train, y_train)
rf_pred = rf_pipeline.predict(X_test)
print("── Random Forest ──")
print(classification_report(y_test, rf_pred, target_names=["Real","Fake"]))
roc = roc_auc_score(y_test, rf_pipeline.predict_proba(X_test)[:,1])
print("ROC-AUC:", round(roc, 4))

# ── 7. Confusion matrix ───────────────────────────────────────────────────────
cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
            xticklabels=["Real","Fake"],
            yticklabels=["Real","Fake"])
plt.title("Random Forest - Confusion Matrix")
plt.ylabel("Actual"); plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("Saved confusion_matrix.png")

# ── 8. Top TF-IDF words for fake vs real ─────────────────────────────────────
tfidf     = rf_pipeline.named_steps["tfidf"]
feature_names = tfidf.get_feature_names_out()
rf_model  = rf_pipeline.named_steps["clf"]

feat_imp = pd.Series(rf_model.feature_importances_, index=feature_names)
feat_imp.nlargest(15).sort_values().plot(kind="barh", color="crimson")
plt.title("Top 15 Words That Signal Fake Reviews")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()
print("Saved feature_importance.png")

# ── 9. Save model ─────────────────────────────────────────────────────────────
joblib.dump(rf_pipeline, "review_model.pkl")
joblib.dump(lr_pipeline, "review_model_lr.pkl")
print("\nModel saved as review_model.pkl")
print("Run app.py to launch the UI!")