from pathlib import Path
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "feedback.csv"
MODEL = ROOT / "sentiment_model.joblib"

def train():
    df = pd.read_csv(DATA)
    X = df["feedback"].astype(str)
    y = df["sentiment"].astype(str)

    # Keep the split stratified so each sentiment appears in both sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Test accuracy:", round(accuracy_score(y_test, predictions), 3))
    print(classification_report(y_test, predictions, zero_division=0))

    # Refit on all examples for the final classroom demo model.
    model.fit(X, y)
    joblib.dump(model, MODEL)
    print(f"Saved model to: {MODEL}")

if __name__ == "__main__":
    train()
