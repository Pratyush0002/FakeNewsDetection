import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from detector import clean_text  # reuse the exact same cleaning function

# ---------------------------------------------------------------
# Always resolve paths relative to THIS file's location, not the
# current working directory, so the script works no matter where
# it is run from in VS Code.
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

FAKE_CSV = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV = os.path.join(DATA_DIR, "True.csv")


def load_data():
    if not os.path.exists(FAKE_CSV) or not os.path.exists(TRUE_CSV):
        raise FileNotFoundError(
            f"Could not find dataset files.\nExpected:\n  {FAKE_CSV}\n  {TRUE_CSV}\n"
            "Make sure the 'data' folder sits next to train_model.py."
        )

    fake_df = pd.read_csv(FAKE_CSV)
    true_df = pd.read_csv(TRUE_CSV)

    fake_df["label"] = 1  # 1 = FAKE
    true_df["label"] = 0  # 0 = REAL

    df = pd.concat([fake_df, true_df], ignore_index=True)
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


def main():
    print("Loading dataset...")
    df = load_data()
    print(f"Loaded {len(df)} rows ({df['label'].sum()} fake, {len(df) - df['label'].sum()} real).")

    print("Cleaning text...")
    df["clean_content"] = df["content"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_content"], df["label"], test_size=0.2, random_state=42
    )

    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_df=0.9, min_df=1, stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["REAL", "FAKE"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))
    print(f"\nSaved model and vectorizer to: {MODEL_DIR}")
    print("You can now run: streamlit run app.py")


if __name__ == "__main__":
    main()
