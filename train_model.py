import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text


def main():
    # Load data
    df = pd.read_csv("data/products.csv")

    X = df["Product Title"].astype(str).apply(clean_text)
    y = df["Category Label"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Vectorization
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Train model
    model = LinearSVC()
    model.fit(X_train_tfidf, y_train)

    # Evaluate
    preds = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    print(f"Model accuracy: {acc:.4f}")

    # Save model
    joblib.dump(model, "models/category_classifier.pkl")
    joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")

    print("Model and vectorizer saved successfully.")


if __name__ == "__main__":
    main()