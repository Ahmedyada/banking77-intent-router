"""The Streamlit page: one support message in, one routed intent out.

What the reader sees is three things about the same prediction: the intent the
model picked, the three intents it considered with their scores, and the words
that pushed the decision towards or away from the winner. All of that is
computed in predictor.py; this file only decides what to draw and when.

Streamlit re-runs this whole script from top to bottom on every interaction
(a keystroke that commits, a button click, a rerun from another widget), so any
value that has to survive a click is kept in st.session_state instead of in a
local variable, which would be thrown away and rebuilt as empty.
"""

import html

import streamlit as st

# The model layer is imported rather than reimplemented here: the same functions
# are exercised by tests/test_predictor.py without a browser, and evaluate.py
# trains the pipeline this module loads, so there is one definition of "how a
# message is scored" in the repository.
from predictor import (
    LOW_SCORE,
    check_message,
    load_model,
    predict_intent,
    score_intents,
    word_contributions,
)

# Must be the first Streamlit call in the script: Streamlit refuses to configure
# the page once anything has been drawn.
st.set_page_config(page_title="Banking Support Intent Router", page_icon="🏦", layout="centered")

# Fail here, at page load, rather than on the first click. A fresh clone has no
# .joblib files (they are gitignored and built by evaluate.py), and an error
# inside the click handler would look like a broken model instead of a missing
# setup step. load_model() raises with the instruction to run evaluate.py, and
# st.stop() ends the script so the rest of the page is not drawn on top of it.
try:
    load_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

# The look of the page is inlined as one stylesheet instead of an asset file:
# the app is meant to run from a clone with nothing but Python dependencies, and
# this keeps the colours and the "slip" card in one place. The class names below
# are used by the markup further down.
st.markdown(
    """
<style>
.block-container {max-width: 760px; padding-top: 3.5rem;}
.hero {background: #0E3440; color: #fff; border-radius: 16px; padding: 28px 30px; margin-bottom: 1.5rem;}
.hero h1 {color: #fff; font-size: 2rem; line-height: 1.2; margin: 0 0 8px; padding: 0;}
.hero p {color: #C9DEE0; margin: 0;}
.slip {border: 2px dashed #9DB8BC; border-radius: 14px; padding: 22px; background: #fff; color: #5A6E78;}
.slip.done {border: 1px solid #0B5D5E; border-left: 8px solid #0B5D5E;}
.slip strong {display: block; font-size: 1.6rem; color: #0B5D5E; margin-top: 4px;}
.score {display: flex; align-items: baseline; gap: 10px; padding: 6px 0; border-bottom: 1px solid #E3EAEC;}
.score .rank {color: #8AA0A6; font-size: 0.85rem; width: 18px;}
.score .name {font-weight: 600; color: #132A36;}
.score .value {margin-left: auto; color: #0B5D5E; font-variant-numeric: tabular-nums;}
.word {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9rem;}
.support {color: #0B5D5E;}
.against {color: #9A3B2E;}
.stButton button {border-radius: 10px;}
</style>
<div class="hero">
  <h1>🏦 Banking Support Intent Router</h1>
  <p>Describe your banking problem and we’ll identify what it’s about.</p>
</div>
""",
    unsafe_allow_html=True,
)

# Three canned messages, one per kind of routing decision the page is worth
# looking at: a card problem, a transfer that has not arrived, and a login
# problem. They exist so a reader can see a correct prediction in one click
# without inventing a banking complaint first.
EXAMPLES = {
    "💳 Card declined": "My card was declined at the supermarket today.",
    "💸 Missing transfer": "I sent a transfer yesterday and it has not arrived.",
    "🔒 Locked out": "I forgot my password and cannot log in.",
}

# Defaults for the four pieces of state the result panel reads. Setting them
# once means the rest of the script can use st.session_state.intent without
# checking whether it exists, including on the very first run.
st.session_state.setdefault("query", "")
st.session_state.setdefault("intent", None)
st.session_state.setdefault("scores", [])
st.session_state.setdefault("explanation", None)


def clear_result():
    """Forget the last prediction.

    Called whenever the input changes, so a result computed from the previous
    message can never sit on screen underneath a new one. A stale intent next to
    fresh text is the most misleading thing this page could show.
    """

    st.session_state.intent = None
    st.session_state.scores = []
    st.session_state.explanation = None


def use_example(text):
    """Fill the text box with an example and drop any result from the old text."""

    st.session_state.query = text
    clear_result()


def reset():
    """Clear the text box and the result panel together."""

    use_example("")


st.subheader("How can we help?")

# max_chars=500 because the training messages are short (12 words on average).
# A long pasted paragraph would be dominated by words the model has never seen
# and its TF-IDF vector would be mostly zeros, which makes the prediction worse
# rather than better; the cap keeps the input in the shape the model was fitted on.
st.text_area(
    "Your problem or inquiry",
    key="query",
    height=150,
    max_chars=500,
    placeholder="For example: I was charged twice for the same purchase.",
    on_change=clear_result,
)

# The model has no use for an account number and no way to protect one, so the
# page says so before anyone types it.
st.caption("Do not include card numbers, PINs or passwords.")

st.write("Or try an example:")
for column, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    column.button(label, on_click=use_example, args=(text,), use_container_width=True)

predict_col, clear_col = st.columns([3, 1])
predict_clicked = predict_col.button("Predict Intent", type="primary", use_container_width=True)
clear_col.button("Clear", on_click=reset, use_container_width=True)

if predict_clicked:
    message = st.session_state.query.strip()
    clear_result()

    # Validation comes before the model, not after. A linear classifier always
    # returns one of its 77 intents with a number attached, so without this
    # check an empty box or an Arabic sentence would come back as a confident
    # label. check_message() decides whether the message is readable at all and
    # returns the reason when it is not.
    status, problem = check_message(message)

    if status != "ok":
        st.warning(problem)
    else:
        # The three calls are cheap (milliseconds) but not instant on a cold
        # pipeline load, so the spinner tells the reader the click registered.
        try:
            with st.spinner("Reading your message..."):
                st.session_state.intent = predict_intent(message)
                st.session_state.scores = score_intents(message, k=3)
                st.session_state.explanation = word_contributions(message, k=5)
        except Exception as e:
            # Deliberately broad: a .joblib written by a different scikit-learn
            # version fails at unpickling, and that must not look like a wrong
            # prediction. The reader gets one plain sentence, the traceback goes
            # to the page for whoever is debugging it.
            st.error("The prediction could not be completed. Please try again.")
            st.exception(e)

st.divider()
st.subheader("Predicted Intent")

if st.session_state.intent:
    # html.escape because the intent name comes from the dataset and is
    # injected into markup, not rendered as text.
    st.markdown(
        f'<div class="slip done">Your message is about<strong>{html.escape(str(st.session_state.intent))}</strong></div>',
        unsafe_allow_html=True,
    )

    top_score = st.session_state.scores[0][1] if st.session_state.scores else 1.0

    # LOW_SCORE (0.50) is not a decision boundary, it is an honesty flag. The
    # scores are uncalibrated, so 0.50 does not mean "50% likely"; it is the
    # point below which the top answer was right often enough to be worth
    # warning about. The intent is still shown, with a sentence saying it is a
    # rough guess, because hiding it would leave the reader with nothing.
    if top_score < LOW_SCORE:
        st.info(
            "The model is not confident about this message: its top score is below "
            f"{LOW_SCORE:.2f}. Treat the intent above as a rough guess."
        )

    # The shortlist is what makes a 77-way classifier usable at a support desk:
    # the reader sees the runner-up intents too, so a wrong first answer is
    # visibly close to the right one rather than just wrong.
    if st.session_state.scores:
        st.markdown("**Top 3 intents**")
        rows = []
        for rank, (name, score) in enumerate(st.session_state.scores, start=1):
            rows.append(
                f'<div class="score"><span class="rank">{rank}</span>'
                f'<span class="name">{html.escape(name)}</span>'
                f'<span class="value">{score:.3f}</span></div>'
            )
        st.markdown("".join(rows), unsafe_allow_html=True)
        # Said out loud because a number between 0 and 1 reads as a probability.
        # These are softmax outputs that were never calibrated, so they rank
        # intents correctly but should not be multiplied into a queue's volume
        # estimates; the test-set figures behind that claim are in predictor.py.
        st.caption(
            "Scores are the model's own output, not calibrated probabilities. "
            "Read them as a ranking between the three intents."
        )

    explanation = st.session_state.explanation

    # A message can be routed with every word pushing against the winner (rare,
    # but it happens on very short messages), so the supports list is the one
    # that has to be non-empty before the block is worth drawing.
    if explanation and explanation["supports"]:
        st.markdown("**Why this prediction**")
        # The explanation is exact rather than sampled: the model is linear over
        # TF-IDF features, so each word's contribution is its weight times its
        # coefficient, and those numbers add up to the score. That is why the
        # page can print them instead of a vague "most important words" list.
        st.caption(
            "Each word's TF-IDF weight in this message multiplied by its Logistic "
            "Regression coefficient for the predicted intent. Positive words push "
            "towards it, negative words push away."
        )

        support_col, against_col = st.columns(2)

        with support_col:
            st.markdown("Words that support it")
            for word, value in explanation["supports"]:
                st.markdown(
                    f'<span class="word support">{html.escape(word)}</span> '
                    f'<span class="support">{value:+.2f}</span>',
                    unsafe_allow_html=True,
                )

        with against_col:
            st.markdown("Words that argue against it")
            # Both halves are shown because the second one is the interesting
            # one: it is what tells the reader whether the prediction is a close
            # call between two intents or a one-sided one.
            if explanation["against"]:
                for word, value in explanation["against"]:
                    st.markdown(
                        f'<span class="word against">{html.escape(word)}</span> '
                        f'<span class="against">{value:+.2f}</span>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<span style="color:#8AA0A6;">None in this message.</span>',
                    unsafe_allow_html=True,
                )
else:
    # An empty slot rather than nothing, so the page does not jump in height
    # when the first result appears.
    st.markdown('<div class="slip">Your result will appear here.</div>', unsafe_allow_html=True)
