"""The model layer behind the Streamlit app.

Three questions about a message: can the model read it at all, which intents
does it rank highest, and which words moved the answer. The pipeline it loads
is the one evaluate.py trains.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class BasicTextCleaner(BaseEstimator, TransformerMixin):
    """Lowercase, then keep only letters, digits, spaces and apostrophes."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        cleaned = []

        for t in X:
            s = "" if t is None else str(t).lower()
            s = re.sub(r"[^a-zA-Z0-9\s']", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
            cleaned.append(s)

        return cleaned


# Pipelines saved by the notebooks recorded the cleaner as __main__.BasicTextCleaner.
# Registering it here lets those files load as well as the ones evaluate.py writes.
import __main__

__main__.BasicTextCleaner = BasicTextCleaner

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "logistic_regression_pipeline.joblib"
LABEL_PATH = BASE_DIR / "label_map.joblib"

# Below this score the prediction is shown but flagged as a low-confidence guess.
LOW_SCORE = 0.50

# Scripts the model was never trained on, checked so a non-English message is
# refused instead of being forced into one of the 77 English intents.
NON_LATIN = re.compile(
    r"[\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)

MISSING_MODEL_MESSAGE = (
    "The model files are not here yet. Run `python evaluate.py` once in this folder "
    "to train them, then reload this page."
)


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file() or not LABEL_PATH.is_file():
        raise FileNotFoundError(MISSING_MODEL_MESSAGE)

    return joblib.load(MODEL_PATH), joblib.load(LABEL_PATH)


def intent_name(label_map, index):
    """Turn a class index into the readable intent name."""
    return str(label_map.get(int(index), index))


def check_message(text):
    """Decide whether a message can be scored at all.

    Returns (status, message). status is "ok" when the message can go to the
    model, otherwise it names the problem and message explains it in plain words.
    """

    if text is None:
        return "empty", "Type your problem or inquiry first, then select Predict Intent."

    text = str(text).strip()

    if not text:
        return "empty", "Type your problem or inquiry first, then select Predict Intent."

    if NON_LATIN.search(text):
        return (
            "non_english",
            "The model was trained on English messages only, so it cannot read this one. "
            "Describe the problem in English and try again.",
        )

    if not any(character.isalpha() for character in text):
        return (
            "no_words",
            "That message has no words in it. Describe the problem in a sentence or two.",
        )

    words = re.findall(r"[A-Za-z']+", text)

    if len(words) < 2:
        return (
            "too_short",
            "That is too short to route. Add a little detail, for example what you were "
            "doing and what went wrong.",
        )

    model, _ = load_model()
    vocabulary = model.named_steps["tfidf"].vocabulary_
    known = [word for word in words if word.lower() in vocabulary]

    if not known:
        return (
            "unknown_words",
            "None of these words appear in the messages the model was trained on, so it "
            "has nothing to work with. Describe the problem in ordinary banking words.",
        )

    if len(known) < 3 and len(known) / len(words) < 0.34:
        return (
            "mostly_unknown",
            "Most of these words are new to the model, so any answer would be a guess. "
            "Try describing the problem in simpler words.",
        )

    return "ok", ""


def predict_intent(text: str) -> str:
    model, label_map = load_model()
    prediction = model.predict([text])[0]
    return intent_name(label_map, prediction)


def score_intents(text, k=3):
    """The k most likely intents with the model's score for each.

    The scores are the model's own output, shown as scores rather than
    probabilities because they are not calibrated: on the test set a score of
    0.9 or more was right 99.0% of the time, but only 57.8% of the messages
    reached it, and scores between 0.5 and 0.9 were right 88.0% of the time.
    """

    model, label_map = load_model()

    scores = model.predict_proba([text])[0]
    order = np.argsort(scores)[::-1][:k]

    return [(intent_name(label_map, model.classes_[i]), float(scores[i])) for i in order]


def word_contributions(text, k=5):
    """Explain the top prediction word by word.

    The model is linear on TF-IDF features, so the score for a class is the sum
    of (tf-idf weight x coefficient) over the words in the message plus an
    intercept. Those products are therefore an exact breakdown of the
    prediction rather than an approximation of it.
    """

    model, label_map = load_model()

    cleaner = model.named_steps["cleaner"]
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["clf"]

    scores = model.predict_proba([text])[0]
    best = int(np.argmax(scores))

    cleaned = cleaner.transform([text])
    row = vectorizer.transform(cleaned).toarray().ravel()
    names = vectorizer.get_feature_names_out()

    contributions = row * classifier.coef_[best]
    present = np.nonzero(row)[0]

    items = [(str(names[i]), float(contributions[i])) for i in present]
    items.sort(key=lambda item: item[1], reverse=True)

    supports = [item for item in items if item[1] > 0]
    against = [item for item in reversed(items) if item[1] < 0]

    return {
        "intent": intent_name(label_map, model.classes_[best]),
        "score": float(scores[best]),
        "supports": supports[:k],
        "against": against[:k],
        "intercept": float(classifier.intercept_[best]),
    }
