import re
import joblib


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text


def main():
    model = joblib.load("models/category_classifier.pkl")
    tfidf = joblib.load("models/tfidf_vectorizer.pkl")

    print("Unesite naziv proizvoda (ili 'exit' za izlaz):")

    while True:
        user_input = input("> ")
        if user_input.lower() == "exit":
            break

        cleaned = clean_text(user_input)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)

        print(f"Predviđena kategorija: {prediction[0]}")


if __name__ == "__main__":
    main()