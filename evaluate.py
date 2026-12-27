"""Train the three models, score them on the test split, print the table.

    python evaluate.py

The first run downloads Banking77 (about 400 KB of Parquet) from Hugging Face
into data/, trains Logistic Regression, Linear SVC and Multinomial Naive Bayes
on the 10,003 training messages, and scores each one on the 3,080 test
messages. It writes:

    results/model_comparison.csv     the table printed below
    results/per_intent_f1.csv        F1 for each of the 77 intents, per model
    results/mcnemar.csv              pairwise significance tests
    logistic_regression_pipeline.joblib   the model the app loads
    linear_svc_pipeline.joblib
    naive_bayes_pipeline.joblib
    label_map.joblib                 intent id -> intent name

Hyperparameters are the ones the notebooks selected (cross-validation for
Logistic Regression, an alpha grid for Naive Bayes, a dev split for the SVC).
They are hard-coded here so that one command reproduces the reported numbers
instead of re-running a grid search.

Why one script instead of the notebooks: the course submission is a notebook
per workstream, and a reader cannot tell which of its cells were the final
answer. This file is that final answer, in the order it runs, with the tuning
already decided. The only randomness left is the seed, so two runs print the
same four decimals, which is what makes the numbers in the README checkable
rather than quoted.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# The cleaner is imported rather than redefined so that the pipeline saved here
# and the pipeline the app loads are the same class, and so a model trained in
# this script can be unpickled by predictor.py without a stub.
from predictor import BasicTextCleaner

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
# One seed for every model. It matters most for the Logistic Regression solver,
# which is the only one of the three whose fit is not fully determined.
RANDOM_STATE = 42

# The published file names of the two splits. Pinned rather than discovered so
# that a change on the Hugging Face side fails loudly instead of silently
# training on a different dataset.
SPLITS = {
    "train": "train-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}
DATASET_URL = "https://huggingface.co/datasets/PolyAI/banking77/resolve/main/data"


def download(split: str, target: Path) -> None:
    """Fetch one split into data/.

    urllib rather than requests or a dataset library: the files are two static
    Parquet objects, and adding a dependency for that would be one more pin to
    keep working. The target directory is data/, which .gitignore excludes, so
    the dataset never ends up in the repository.
    """

    url = f"{DATASET_URL}/{SPLITS[split]}"
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {split} split from {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        target.write_bytes(response.read())


def load_split(split: str):
    """Return (texts, labels, intent names) for one split."""

    path = DATA_DIR / SPLITS[split]
    if not path.exists():
        download(split, path)

    table = pq.read_table(path)
    texts = table.column("text").to_pylist()
    labels = np.asarray(table.column("label").to_pylist(), dtype=int)

    # The 77 intent names live in the file's Hugging Face metadata, next to the
    # integer labels they stand for. Reading them from there instead of pasting
    # a list into the source keeps the names in the dataset's own spelling
    # (including its oddities such as "reverted_card_payment?") and keeps the
    # id-to-name mapping impossible to get out of step with the labels.
    metadata = json.loads(table.schema.metadata[b"huggingface"].decode())
    names = metadata["info"]["features"]["label"]["names"]
    return texts, labels, names


def build_models():
    """The three pipelines, with the settings each notebook ended up with.

    Every vectoriser setting below is a decision, not a default:

    ngram_range=(1, 1) for all three, because the preprocessing notebook
    compared unigrams with unigrams plus bigrams on a held-out slice and plain
    unigrams won (the numbers are in the README). The messages average twelve
    words, so a bigram is usually a phrase that occurs once in 10,003 messages:
    it costs a feature and carries almost no evidence.

    min_df=1 because the corpus is small and the rare words are the point. An
    intent such as "card_arrival" is decided by words like "arrive" or
    "delivery", which are not frequent enough to survive a higher cut-off.

    sublinear_tf=True applies log damping to term frequency, so a word used five
    times counts roughly 1 + log 5 rather than 5. It keeps one repeated word
    from dominating a short message, and it is the setting the tuned pipelines
    in the notebooks used.

    max_features=15000 only on the SVC: that pipeline started from a 15,000
    feature cap and the grid never varied it, so keeping it is what reproduces
    the reported 0.8948. max_df=1.0 on Naive Bayes is the default written out
    explicitly because the notebook wrote it; it excludes nothing.

    C=20 for Logistic Regression and alpha=0.1 for Naive Bayes are the winners
    of their searches (3-fold cross-validation and a seven-point alpha grid, both
    on the training split only). C=1.0 for the SVC is its grid winner, but that
    grid scored its settings on a development split and then reported the winner
    on the same split, so its 0.8948 is an optimistic estimate; the README says
    so plainly.
    """

    return {
        "Logistic Regression": Pipeline([
            ("cleaner", BasicTextCleaner()),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=1, sublinear_tf=True)),
            ("clf", LogisticRegression(C=20, max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Linear SVC": Pipeline([
            ("cleaner", BasicTextCleaner()),
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 1), min_df=1, max_features=15000, sublinear_tf=True,
            )),
            ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        ]),
        "Naive Bayes": Pipeline([
            ("cleaner", BasicTextCleaner()),
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 1), min_df=1, max_df=1.0, sublinear_tf=True,
            )),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
    }


def evaluate(model, X_train, y_train, X_test, y_test):
    """Fit and score one pipeline on the test split.

    Six numbers are recorded, and each one answers a different question:

    Accuracy: the share of the 3,080 test messages routed correctly. It is
    readable here because the test split has exactly 40 messages per intent, so
    a model cannot raise accuracy by being good at the common intents only.

    Macro precision, recall and F1: the same three figures computed per intent
    and then averaged with every intent weighted equally. This is the honest
    headline, because the training split is not balanced (187 messages for the
    largest intent, 35 for the smallest) and a model can look fine on accuracy
    while being useless on the rare intents that macro F1 exposes.

    Weighted F1: the same average weighted by how many test messages each intent
    has. Reported next to macro F1 so the gap between them is visible; a wide gap
    means the small intents are the weak ones.

    Top-3 accuracy: how often the right intent is anywhere in the three the app
    shows. This is the number that matters for the interface, which presents a
    shortlist rather than a single answer.

    Train accuracy: the fit on the data it learned from. Read against test
    accuracy it is the overfitting check, and here the gap is large and
    deliberate: Logistic Regression reaches 0.9962 on what it has seen and 0.8974
    on what it has not, which is what a high-dimensional TF-IDF model with
    min_df=1 is expected to do on 10,003 short messages.

    Predict ms/query: wall-clock time for one prediction, for whether a support
    queue could put this in front of an agent at all.
    """

    started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    # Timing the batch and dividing, rather than timing a single call, because
    # one call is too short to measure reliably on its own.
    started = time.perf_counter()
    predictions = model.predict(X_test)
    predict_ms = (time.perf_counter() - started) * 1000 / len(X_test)

    # Top-3 needs a score per class, and the SVC has none: it has a decision
    # function, which is a monotone stand-in for confidence. top_k_accuracy_score
    # only ranks, so the two kinds of score can be passed through the same call
    # without turning either of them into a probability.
    scores = (
        model.predict_proba(X_test)
        if hasattr(model, "predict_proba")
        else model.decision_function(X_test)
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="macro", zero_division=0
    )

    return {
        "model": model,
        "predictions": predictions,
        "Accuracy": accuracy_score(y_test, predictions),
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": f1,
        "Weighted F1": f1_score(y_test, predictions, average="weighted"),
        # labels=model.classes_ because a class absent from the predictions
        # would otherwise be dropped and shift the column indices.
        "Top-3 Accuracy": top_k_accuracy_score(y_test, scores, k=3, labels=model.classes_),
        "Train accuracy": accuracy_score(y_train, model.predict(X_train)),
        "Predict ms/query": predict_ms,
        "Fit seconds": fit_seconds,
    }


def mcnemar(results, y_test):
    """Pairwise test: is the difference between two models real or noise?

    Counts the messages where exactly one of the two is right and asks whether
    that split is consistent with a coin flip (exact binomial test, which is the
    exact form of McNemar's test).

    The question it answers is the one a results table cannot: two accuracies a
    few tenths apart might come from two models that fail on the same messages
    plus a handful of coin flips. Only the messages where the two disagree carry
    information about which model is better; the ones both get right, or both
    get wrong, are ignored because they cannot separate them. Under the null
    hypothesis each disagreement is a fair coin, so a p-value above 0.05 means
    the gap is not distinguishable from noise at this test-set size.

    The exact binomial is used instead of the chi-square form of McNemar because
    the discordant counts here are small (tens, not thousands), where the
    chi-square approximation is not reliable.
    """

    names = list(results)
    rows = []
    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            correct_a = results[name_a]["predictions"] == y_test
            correct_b = results[name_b]["predictions"] == y_test
            # The two discordant cells: A right and B wrong, and the reverse.
            only_a = int((correct_a & ~correct_b).sum())
            only_b = int((~correct_a & correct_b).sum())
            # Both zero means the models agree on every message, so there is no
            # evidence either way and the honest p-value is 1.0 rather than a
            # division by zero.
            p_value = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
            rows.append({
                "A": name_a,
                "B": name_b,
                "only A correct": only_a,
                "only B correct": only_b,
                "p-value": p_value,
            })
    return rows


def format_table(rows) -> str:
    """Fixed-width table, aligned so it can be pasted into the report as is."""

    header = f"{'Model':<20}{'Accuracy':>10}{'Macro F1':>10}{'Weighted':>10}{'Top-3':>8}{'Train':>8}{'ms/query':>10}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row['Model']:<20}{row['Accuracy']:>10.4f}{row['Macro F1']:>10.4f}"
            f"{row['Weighted F1']:>10.4f}{row['Top-3 Accuracy']:>8.4f}"
            f"{row['Train accuracy']:>8.4f}{row['Predict ms/query']:>10.4f}"
        )
    return "\n".join(lines)


def main() -> int:
    print("loading Banking77")
    X_train, y_train, intent_names = load_split("train")
    X_test, y_test, test_names = load_split("test")
    # A cheap guard against the two files drifting apart: if the intent list
    # differed, label_map would silently point every prediction at the wrong
    # name and every number below would still look plausible.
    assert intent_names == test_names, "train and test splits disagree on the intent list"
    print(f"train {len(X_train):,} messages, test {len(X_test):,} messages, {len(intent_names)} intents\n")

    label_map = {index: name for index, name in enumerate(intent_names)}

    results = {}
    for name, model in build_models().items():
        print(f"training {name} ...", flush=True)
        results[name] = evaluate(model, X_train, y_train, X_test, y_test)

    rows = []
    for name, result in results.items():
        # The fitted model and the 3,080 predictions are dropped from the table:
        # one is not printable and the other is already summarised by the scores
        # next to it.
        rows.append({"Model": name, **{k: v for k, v in result.items()
                                       if k not in {"model", "predictions"}}})
    # Sorted by macro F1 rather than accuracy, because that is the metric the
    # comparison is decided on: it weights the 77 intents equally instead of
    # letting the common ones carry the score.
    rows.sort(key=lambda row: row["Macro F1"], reverse=True)

    print()
    print(format_table(rows))

    comparisons = mcnemar(results, y_test)
    print("\nMcNemar (exact binomial) on the test set:")
    for row in comparisons:
        p_text = "p < 0.001" if row["p-value"] < 0.001 else f"p = {row['p-value']:.3f}"
        print(
            f"  {row['A']} vs {row['B']}: "
            f"{row['only A correct']} vs {row['only B correct']} messages, {p_text}"
        )

    # results/ is created here rather than at import so that importing this
    # module (as the tests do) leaves the working tree alone.
    RESULTS_DIR.mkdir(exist_ok=True)

    # The three CSVs are the machine-readable half of the table above: the
    # comparison itself for the report, the significance tests next to it, and
    # the per-intent F1 for finding which intents the models confuse.
    with open(RESULTS_DIR / "model_comparison.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(RESULTS_DIR / "mcnemar.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    per_intent = {"intent": intent_names}
    for name, result in results.items():
        per_intent[name] = f1_score(y_test, result["predictions"], average=None)
    with open(RESULTS_DIR / "per_intent_f1.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["intent", *results])
        for index, intent in enumerate(intent_names):
            writer.writerow([intent, *[round(per_intent[n][index], 4) for n in results]])

    # The whole pipeline is saved, not just the classifier: the cleaner and the
    # vectoriser are fitted state (the vocabulary especially), and loading a
    # classifier without them would mean rebuilding the features by hand and
    # getting a different vocabulary than the one the coefficients were fitted on.
    files = {
        "logistic_regression_pipeline.joblib": "Logistic Regression",
        "linear_svc_pipeline.joblib": "Linear SVC",
        "naive_bayes_pipeline.joblib": "Naive Bayes",
    }
    for filename, model_name in files.items():
        joblib.dump(results[model_name]["model"], BASE_DIR / filename)
    joblib.dump(label_map, BASE_DIR / "label_map.joblib")

    print(f"\nwrote {RESULTS_DIR.name}/ and the .joblib files next to this script.")
    print("next: streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
