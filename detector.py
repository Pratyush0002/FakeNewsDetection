import os
import re
import string
import joblib

# ---------------------------------------------------------------
# Always resolve paths relative to THIS file's location, not the
# current working directory. This is the key fix for path errors.
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")


def clean_text(text: str) -> str:
    """Basic cleaning: lowercase, remove punctuation/numbers/extra spaces."""
    text = str(text).lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class NewsDetector:
    """Wraps the trained model + vectorizer for easy reuse in app.py."""

    def __init__(self):
        if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
            raise FileNotFoundError(
                "Model files not found in the 'models' folder.\n"
                "Please run 'python train_model.py' first to train and "
                "save the model before starting the Streamlit app."
            )
        self.model = joblib.load(MODEL_PATH)
        self.vectorizer = joblib.load(VECTORIZER_PATH)

    def predict(self, text: str):
        """
        Returns a tuple: (label, confidence)
        label is "FAKE" or "REAL"
        confidence is a float between 0 and 1
        """
        cleaned = clean_text(text)
        vector = self.vectorizer.transform([cleaned])
        prediction = self.model.predict(vector)[0]
        probabilities = self.model.predict_proba(vector)[0]
        confidence = max(probabilities)
        label = "FAKE" if prediction == 1 else "REAL"
        return label, round(float(confidence) * 100, 2)


def models_exist() -> bool:
    """Helper used by app.py to show a friendly message if training hasn't run yet."""
    return os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)
