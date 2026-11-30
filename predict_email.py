
import re
import ipaddress
import joblib
import pandas as pd

MODEL_FILE = "phishing_model.joblib"

SUSPICIOUS_WORDS = [
    "urgent", "verify", "verification", "suspended", "password",
    "login", "credentials", "click here", "act now", "locked",
    "confirm", "account", "claim", "winner", "unusual activity"
]

SHORTENERS = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly"
]

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+",
    re.I
)
def email_to_text(df):
    subject = df["subject"].fillna("").astype(str)
    body = df["body"].fillna("").astype(str)

    return (subject + " " + body).tolist()

def structural_features(texts):
    rows = []

    for text in texts:
        low = text.lower()
        urls = URL_PATTERN.findall(text)

        ip_url_count = 0
        shortened_count = 0

        for url in urls:
            cleaned = re.sub(
                r"^https?://", "", url, flags=re.I
            )

            host = cleaned.split("/")[0].split(":")[0]

            try:
                ipaddress.ip_address(host)
                ip_url_count += 1
            except ValueError:
                pass

            if any(
                shortener in host.lower()
                for shortener in SHORTENERS
            ):
                shortened_count += 1

        keyword_count = sum(
            low.count(word) for word in SUSPICIOUS_WORDS
        )

        uppercase_words = sum(
            1 for word in re.findall(r"\b[A-Z]{3,}\b", text)
        )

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
    try:
        model = joblib.load(MODEL_FILE)
    except FileNotFoundError:
        print("Model not found. Run: python train_model.py")
        return

    print("Paste an email.")
    print("Type END on a new line when finished:\n")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        lines.append(line)

    text = "\n".join(lines)

    email = pd.DataFrame([
        {
            "subject": "",
            "body": text
        }
    ])

    prediction = int(model.predict(email)[0])

    if prediction == 1:
        print("\nPrediction: Phishing")
    else:
        print("\nPrediction: Safe")

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(email)[0][prediction]
        print(f"Model confidence: {probability * 100:.2f}%")

    print("\nNote: This is an educational model.")
    print("Do not rely on it alone to decide whether an email is safe.")


if __name__ == "__main__":
    main()
