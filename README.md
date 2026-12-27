# Banking77 Support Intent Router

Route a customer support message to one of 77 banking intents with TF-IDF and
linear classifiers, then show the answer, the scores behind it and the words
that caused it.

![The app after a prediction](screenshots/02-prediction.png)

A message like *"My card was declined at the supermarket today."* comes back as
`declined_card_payment`, with the next two candidates and their scores, and a
word-by-word breakdown of why the model chose it. Input the model cannot read,
such as Arabic or a two-word message, is refused with a reason instead of being
forced into an intent.

## The dataset

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) (Casanueva et al.,
2020): 13,083 real customer support messages, each labelled with one of 77
intents such as `card_arrival`, `pending_transfer` or `verify_my_identity`.

| | Messages | Notes |
| --- | --- | --- |
| Training split | 10,003 | Uneven: 187 messages for the largest intent, 35 for the smallest (5.34x) |
| Test split | 3,080 | Exactly 40 per intent, so accuracy and macro-F1 can be read side by side |

The messages are short (12 words on average) and written informally, with typos
and little punctuation. That is why the project compares classical models on
TF-IDF features rather than reaching for a transformer.

`evaluate.py` downloads both splits (about 400 KB) on the first run.

## Results

Measured on the 3,080 test messages by `python evaluate.py`. These are the
numbers the script prints; nothing here is typed in by hand.

| Model | Test accuracy | Macro F1 | Top-3 accuracy | Train accuracy |
| --- | --- | --- | --- | --- |
| Logistic Regression | **0.8974** | **0.8977** | 0.9695 | 0.9962 |
| Linear SVC | 0.8948 | 0.8947 | 0.9633 | 0.9842 |
| Multinomial Naive Bayes | 0.8516 | 0.8495 | 0.9513 | 0.9470 |

Logistic Regression makes 316 errors out of 3,080. It and the Linear SVC are
statistically indistinguishable: on the 92 messages where exactly one of the two
is right the split is 50 to 42, and McNemar's exact test gives p = 0.466. Both
beat Naive Bayes clearly (p < 0.001).

Logistic Regression is the shipped model, and not because its score is higher.
It produces class probabilities, which the interface needs to show a top-3 list
and a confidence warning, and its hyperparameters (C=20, unigrams, `min_df=1`)
were chosen by 3-fold cross-validation on the training split only, so its test
score is fully held out.

## Why the notebook has so much preprocessing code

The course submission is a single notebook that carries the whole study, not
just the pipeline that survived it, so most of its preprocessing cells are
comparisons that were run once and kept as the record of the search. The merged
notebook deliberately compares six cleaning variants and five TF-IDF
configurations before anything is trained for real. What is in this repository
is the winner of those comparisons, so the length is in the notebook and the
answer is in `evaluate.py`.

The six cleaning combinations, scored with the same classifier on the same
split, from `final_preprocessing_tfidf_results.csv` in the submission (8,002
training messages, 2,001 held out, Logistic Regression at its default `C`, so
the ranking is about the text and not the model):

| Cleaning and features | Accuracy | Macro F1 |
| --- | --- | --- |
| Clean + Unigram | **0.8566** | **0.8486** |
| Stopwords + Lemmatization + Unigram | 0.8506 | 0.8464 |
| Stopwords + Unigram | 0.8486 | 0.8431 |
| Clean + Unigram & Bigram | 0.8471 | 0.8326 |
| Stopwords + Lemmatization + Unigram & Bigram | 0.8401 | 0.8347 |
| Stopwords + Unigram & Bigram | 0.8286 | 0.8211 |

The study also ran the vectoriser on its own over five configurations: unigram;
unigram and bigram; bigram with `max_features=5000`; bigram with `min_df=2`; and
bigram with `min_df=2` and `max_df=0.95`. Its full ranking is in
`tfidf_tuning_comparison.csv`. What came out of it into the shipped pipeline is
the plain unigram setting with `min_df=1`, the same setting as the winning row
of the table above. Both tables are validation-split numbers, which is why they
sit a few points under the test-set figures above: a different split, an
untuned classifier, and no sublinear term weighting.

The shipped pipeline is the first row of the table: the cleaner in
`predictor.py` (lowercase, punctuation to a space, collapse whitespace) with
unigram TF-IDF at `min_df=1`, and then the classifier that each model notebook
tuned on top of it. Three reasons it won, all of them visible in the table:

- **Stopword removal loses signal here.** Support messages are short and their
  intent often lives in exactly the words a stopword list deletes: *not*,
  *how*, *why*, *still*, *when*. "My card was declined" and "my card was not
  declined" are different intents, and the second one becomes the first after
  stopword removal. Every stopword variant scores below the clean variant with
  the same features.
- **Lemmatization recovers a little, not enough.** With stopwords already
  removed it adds 0.002 accuracy over plain unigrams (0.8506 against 0.8486),
  but it never closes the gap to the clean row, and the corpus is full of typos
  that no lemmatizer fixes.
- **Bigrams add features that almost never repeat.** With 10,003 messages
  averaging twelve words, most bigrams occur once. They enlarge the vocabulary,
  slow the fit and give the classifier almost no evidence it can generalise
  from, which is why every bigram row is below its unigram counterpart.

`min_df=1` follows from the same reasoning: the words that decide the rare
intents are rare words, and cutting them out removes the only evidence those
intents have. The apostrophe is kept by the cleaner so that contractions stay
one token instead of splitting into a word plus a stray letter.

## Run it

Two commands train everything and print the table above:

```bash
pip install -r requirements.txt
python evaluate.py
```

That takes about 30 seconds on a laptop, including the dataset download. It
writes `results/model_comparison.csv`, `results/per_intent_f1.csv`,
`results/mcnemar.csv` and the four `.joblib` files the app loads.

Then launch the interface:

```bash
streamlit run app.py
```

Open http://localhost:8501. Try *"My card was declined at the supermarket
today."*, or the Arabic message *"كارت البنك بتاعي مش شغال"* to see it refuse.

## What the app does

**Top-3 with scores.** The three most likely intents and the model's score for
each. The scores are the model's own output, shown as a ranking rather than as
calibrated probabilities: on the test set a score of 0.9 or more was right 99.0%
of the time, but only 57.8% of messages reached it. Below 0.50 the answer is
still shown but flagged as a guess.

**Word-level explanation.** Because the model is linear over TF-IDF features,
the score for a class is exactly the sum of (TF-IDF weight x coefficient) over
the words in the message plus an intercept. The app shows the five words pushing
towards the predicted intent and the five pushing away, with the exact numbers.
No sampling, so no explanation noise.

**Refusals.** Empty, wordless, shorter than two words, non-Latin script, or made
of words the model has never seen: each case is refused with a sentence saying
why, instead of returning a confident-looking label.

| Start | Refusing an unreadable message |
| --- | --- |
| ![Start screen](screenshots/01-start.png) | ![Arabic message refused](screenshots/03-refusal.png) |

## What is in the repository

| File | What it does |
| --- | --- |
| `evaluate.py` | Trains the three models, scores them on the test split, prints the table, writes the CSVs and the `.joblib` files |
| `predictor.py` | Model layer: loads the pipeline, validates input, ranks intents, produces the word contributions |
| `app.py` | The Streamlit interface |
| `tests/test_predictor.py` | 70 tests: model loading, expected intents for real messages, ordering of the top-3, and every refusal case |
| `screenshots/` | Captured from the running app |
| `Banking77-Complete-Project.ipynb` | The course submission notebook: the full study, every preprocessing and TF-IDF comparison, with outputs |
| `Banking77-Project-Report.pdf` | The written report |
| `Banking77-Slides.pdf` | The presentation slides |
| `data/`, `results/`, `*.joblib` | Not in git; `evaluate.py` creates them |
Run the tests after `evaluate.py` has produced the model files:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Limitations

Both of these are documented in the project report and are visible in the
numbers rather than hidden by them.

**The Linear SVC figure is not fully held out.** Its grid search scored each
setting on a development split and then reported the winner on data that had
already been used to choose it. The tuned 0.8948 should be read as an optimistic
estimate. It does not change the choice of model, because the two are tied on
the honest comparison anyway.

**The saved Naive Bayes model does not match its row in the table.** The
`.joblib` file in the course submission was trained on 8,002 of the 10,003
training rows and scores 0.8386 on the test set. The 0.8516 above comes from
refitting Naive Bayes on all 10,003 rows, which is what makes the three-way
comparison like for like. This repository has no such split: `evaluate.py`
trains all three models on the full training split, so the numbers it prints are
directly comparable.

Two smaller things worth knowing. The 77 intent names include the dataset's own
oddities (`Refund_not_showing_up`, `reverted_card_payment?`), kept as they are
so predictions line up with the published labels. And the scores are uncalibrated,
as described above.

## About this project

A university team project for the Machine Learning course at Beni Suef
University, December 2026, built by four students and split by workstream. The
dataset inspection, the preprocessing and TF-IDF study, the Naive Bayes model,
the explainability notebook and the Streamlit application were mine. A teammate
built the Linear SVC and another built the Logistic Regression and the
three-model comparison that this repository's `evaluate.py` follows.

This repository is my copy of that work: the pipeline as it runs end to end, one
script that reproduces the comparison, and the interface, all of it arranged so
that a clean machine can run it. The course submission itself was a Jupyter
notebook plus a written report.

## What I would do next

1. **Calibrate the scores** so a threshold can be trusted in a queue rather than
   read as a ranking. Platt scaling on a held-out slice is the obvious first try.
2. **Test the explanations.** The word contributions are exact for this model,
   but "exact" is not the same as "faithful". A deletion test (remove the
   highlighted words and see whether the prediction changes) would show whether
   the words the app displays are the ones the decision depends on.
3. **A transformer baseline.** A small fine-tuned model would show how much of
   the remaining 10% of errors is the linear model's ceiling and how much is the
   task. That comparison is what makes the classical result meaningful.
4. **The Arabic version.** ArBanking77 is the same task in Arabic, which is where
   this kind of router is actually used in this market.

## Reproducibility

Seeds are fixed (`random_state=42`) and the splits are the published files, so
the table is deterministic: two runs give the same numbers to four decimals.

The numbers above come from a clean virtual environment built only from
`requirements.txt` on Python 3.10, in which `python evaluate.py` and
`python -m pytest` were both run end to end. Every pin either ships a Python
3.13 wheel or is pure Python, so the same file installs on the Python 3.13
Windows machine this was written on.
