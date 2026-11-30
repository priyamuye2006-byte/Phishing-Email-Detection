import re
import ipaddress
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

DATA_FILE = "emails_dataset.csv"
MODEL_FILE = "phishing_model.joblib"

SUSPICIOUS_WORDS = [
    "urgent", "verify", "verification", "suspended", "password",
    "login", "credentials", "click here", "act now", "locked",
    "confirm", "account", "claim", "winner", "unusual activity"
]
SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly"]
URL_PATTERN = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.I)

def email_to_text(df):
    """Combine subject and body columns for TF-IDF."""
    subject = df["subject"].fillna("").astype(str)
    body = df["body"].fillna("").astype(str)
    return (subject + " " + body).tolist()

def structural_features(texts):
    """Return numeric URL/keyword/formatting features for each email."""
    rows = []
    for text in texts:
        low = text.lower()
        urls = URL_PATTERN.findall(text)
        ip_url_count = 0
        shortened_count = 0
        for url in urls:
            cleaned = re.sub(r"^https?://", "", url, flags=re.I)
            host = cleaned.split("/")[0].split(":")[0]
            try:
                ipaddress.ip_address(host)
                ip_url_count += 1
            except ValueError:
                pass
            if any(shortener in host.lower() for shortener in SHORTENERS):
                shortened_count += 1

        keyword_count = sum(low.count(word) for word in SUSPICIOUS_WORDS)
        uppercase_words = sum(1 for word in re.findall(r"\b[A-Z]{3,}\b", text))
        rows.append([
            len(text),
            len(urls),
            ip_url_count,
            shortened_count,
            keyword_count,
            text.count("!"),
            uppercase_words,
            int("$" in text),
            int("@" in text)
        ])
    return rows

def main():
    df = pd.read_csv(DATA_FILE)
    required = {"subject", "body", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain columns: subject, body, label")

    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    mapping = {"phishing": 1, "safe": 0, "legitimate": 0, "1": 1, "0": 0}
    df["target"] = df["label"].map(mapping)
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)

    X = df[["subject", "body"]].fillna("")
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    features = FeatureUnion([
        ("tfidf", Pipeline([
            ("combine", FunctionTransformer(email_to_text, validate=False)),
            ("vectorizer", TfidfVectorizer(
                lowercase=True, stop_words="english",
                ngram_range=(1, 2), max_features=12000
            ))
        ])),
        ("structure", Pipeline([
            ("combine", FunctionTransformer(email_to_text, validate=False)),
            ("features", FunctionTransformer(structural_features, validate=False))
        ]))
    ])

    model = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["Safe", "Phishing"]))

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Safe", "Phishing"]
    )
    display.plot(values_format="d")
    plt.title("Phishing Email Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    joblib.dump(model, MODEL_FILE)
    print(f"\nSaved trained model to {MODEL_FILE}")
    print("Saved confusion matrix to confusion_matrix.png")

if __name__ == "__main__":
    main()
