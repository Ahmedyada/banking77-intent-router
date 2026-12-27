"""Tests for the predictor behind the Streamlit app.

Run from the repository root, after evaluate.py has produced the model files:

    python -m pytest -q

The tests cover six things: the saved model files load and have the structure the
app expects, ordinary banking messages get a plausible intent with a confidence
between 0 and 1 and an ordered top three, and the four refusal cases (empty,
short, non-English, unknown words) behave as designed, including the sentence
the interface shows for each one.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pytest

import predictor

HERE = Path(__file__).resolve().parent.parent

MODEL_FILE = "logistic_regression_pipeline.joblib"
LABEL_FILE = "label_map.joblib"

# Real banking messages and the intent each one should be routed to. The expected
# values were checked by hand against the Banking77 intent list.
VALID_MESSAGES = [
    ("My card was declined at the supermarket today.", "declined_card_payment"),
    ("I sent a transfer yesterday and it has not arrived.", "transfer_not_received_by_recipient"),
    ("How do I link this new card?", "card_linking"),
    ("How do I retrieve my card from the machine?", "card_swallowed"),
    ("Why was I charged a fee for paying with my card in euros?", "card_payment_fee_charged"),
    ("I forgot my passcode and cannot log in.", "passcode_forgotten"),
    ("My card payment was taken twice.", "transaction_charged_twice"),
]

EMPTY_INPUTS = ["", "   ", "\n\t", None]
NO_WORD_INPUTS = ["!!!", "12345", "?!?! :)"]
SHORT_INPUTS = ["Hi", "card", "Help"]
NON_ENGLISH_INPUTS = [
    "كيف حالك",                       # Arabic
    "你好，我的卡丢了",                  # Chinese
    "カードが使えません",                 # Japanese
]
UNKNOWN_WORD_INPUTS = ["asdf qwer zxcv", "zzzz qqqq wwww"]
MOSTLY_UNKNOWN_INPUTS = ["asdf qwer zxcv card", "blorp snarf card"]


# ---------------------------------------------------------------- model loading

@pytest.mark.parametrize("filename", [MODEL_FILE, LABEL_FILE])
def test_model_file_is_present(filename):
    assert (HERE / filename).is_file(), f"{filename} is missing from {HERE}"


def test_pipeline_has_the_steps_the_app_uses():
    model = joblib.load(HERE / MODEL_FILE)
    assert list(model.named_steps) == ["cleaner", "tfidf", "clf"]
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba"), "the app needs predict_proba to show scores"
    assert len(model.classes_) == 77


def test_label_map_covers_every_class():
    model = joblib.load(HERE / MODEL_FILE)
    label_map = joblib.load(HERE / LABEL_FILE)
    assert len(label_map) == 77
    assert set(label_map) == set(range(77))
    assert all(isinstance(name, str) for name in label_map.values())
    assert len(label_map) == len(model.classes_)


def test_load_model_returns_the_saved_objects():
    model, label_map = predictor.load_model()
    assert list(model.classes_) == list(joblib.load(HERE / MODEL_FILE).classes_)
    assert label_map == joblib.load(HERE / LABEL_FILE)


def test_cleaner_lowercases_and_drops_punctuation():
    cleaner = predictor.BasicTextCleaner()
    assert cleaner.transform(["My Card, DECLINED!!"]) == ["my card declined"]
    assert cleaner.transform([None]) == [""]


# ------------------------------------------------------------- valid predictions

@pytest.mark.parametrize("message,expected", VALID_MESSAGES)
def test_valid_message_is_accepted(message, expected):
    status, note = predictor.check_message(message)
    assert status == "ok", f"{message!r} was refused: {status} {note}"
    assert note == ""


@pytest.mark.parametrize("message,expected", VALID_MESSAGES)
def test_valid_message_gets_the_expected_intent(message, expected):
    assert predictor.predict_intent(message) == expected


@pytest.mark.parametrize("message,expected", VALID_MESSAGES)
def test_confidence_is_between_zero_and_one(message, expected):
    top = predictor.score_intents(message, k=3)
    assert len(top) == 3
    for name, score in top:
        assert 0.0 <= score <= 1.0, f"{name} scored {score}"
    assert isinstance(top[0][0], str) and top[0][0] == expected


@pytest.mark.parametrize("message,expected", VALID_MESSAGES)
def test_top_three_comes_back_ordered(message, expected):
    top = predictor.score_intents(message, k=3)
    scores = [score for _, score in top]
    assert scores == sorted(scores, reverse=True), f"not ordered: {top}"
    names = [name for name, _ in top]
    assert len(set(names)) == 3, "the same intent appears twice"
    assert names[0] == predictor.predict_intent(message)


def test_top_score_is_the_model_probability():
    model, label_map = predictor.load_model()
    message = VALID_MESSAGES[0][0]
    scores = model.predict_proba([message])[0]
    top_name, top_score = predictor.score_intents(message, k=3)[0]
    assert top_score == pytest.approx(float(scores.max()), abs=1e-9)
    assert top_name == label_map[int(np.argmax(scores))]


def test_explanation_words_come_from_the_message():
    message = VALID_MESSAGES[1][0]
    explanation = predictor.word_contributions(message)
    words_in_message = set(predictor.BasicTextCleaner().transform([message])[0].split())
    assert explanation["intent"] == predictor.predict_intent(message)
    for word, contribution in explanation["supports"]:
        assert word in words_in_message, f"{word} is not in the message"
        assert contribution > 0
    for word, contribution in explanation["against"]:
        assert word in words_in_message, f"{word} is not in the message"
        assert contribution < 0


def test_explanation_lists_the_strongest_words_first():
    explanation = predictor.word_contributions(VALID_MESSAGES[0][0])
    supports = [value for _, value in explanation["supports"]]
    against = [value for _, value in explanation["against"]]
    assert supports == sorted(supports, reverse=True)
    assert against == sorted(against)
    assert len(supports) <= 5 and len(against) <= 5


def test_vague_message_falls_below_the_low_confidence_threshold():
    top_name, top_score = predictor.score_intents("I have a problem with my card.", k=3)[0]
    assert top_score < predictor.LOW_SCORE, "this message should trigger the low-confidence band"


def test_low_score_threshold_is_the_documented_value():
    assert predictor.LOW_SCORE == 0.50


# ------------------------------------------------------------------- refusals

@pytest.mark.parametrize("text", EMPTY_INPUTS)
def test_empty_input_is_refused(text):
    status, note = predictor.check_message(text)
    assert status == "empty"
    assert "Type your problem or inquiry first" in note


@pytest.mark.parametrize("text", NO_WORD_INPUTS)
def test_input_without_words_is_refused(text):
    status, note = predictor.check_message(text)
    assert status == "no_words"
    assert "no words" in note.lower()


@pytest.mark.parametrize("text", SHORT_INPUTS)
def test_short_input_is_refused(text):
    status, note = predictor.check_message(text)
    assert status == "too_short"
    assert "too short" in note.lower()
    assert "detail" in note.lower()


@pytest.mark.parametrize("text", NON_ENGLISH_INPUTS)
def test_non_english_input_is_refused(text):
    status, note = predictor.check_message(text)
    assert status == "non_english"
    assert "English" in note


@pytest.mark.parametrize("text", UNKNOWN_WORD_INPUTS)
def test_unknown_words_are_refused(text):
    status, note = predictor.check_message(text)
    assert status == "unknown_words"
    assert "trained on" in note


@pytest.mark.parametrize("text", MOSTLY_UNKNOWN_INPUTS)
def test_mostly_unknown_words_are_refused(text):
    status, note = predictor.check_message(text)
    assert status == "mostly_unknown"
    assert "new to the model" in note


@pytest.mark.parametrize(
    "text",
    EMPTY_INPUTS[0:1] + NO_WORD_INPUTS + SHORT_INPUTS + NON_ENGLISH_INPUTS
    + UNKNOWN_WORD_INPUTS + MOSTLY_UNKNOWN_INPUTS,
)
def test_every_refusal_explains_itself(text):
    status, note = predictor.check_message(text)
    assert status != "ok", "this input should not reach the model"
    assert len(note) > 20, "the refusal has to say what to do instead"
    assert note.strip() == note and note.endswith(".")
