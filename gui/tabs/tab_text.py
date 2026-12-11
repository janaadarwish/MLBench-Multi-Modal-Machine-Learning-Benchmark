
from pathlib import Path
import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


ROOT = Path(__file__).resolve().parents[2] / "part_c_text"


@st.cache_resource
def load_models():
    logistic = joblib.load(ROOT / "logistic_spam_model.pkl")
    ensemble = joblib.load(ROOT / "ensemble_model.pkl")
    svm = ensemble.named_estimators_["svm"]
    return logistic, svm


@st.cache_resource
def load_text_tools():
    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("english")

    stop_words = set(words)
    stop_words.discard("not")
    stop_words.discard("no")
    stop_words.discard("nor")
    stop_words.discard("doing")
    stop_words.discard("where")

    stemmer = PorterStemmer()

    return stop_words, stemmer


def clean_text(message):
    stop_words, stemmer = load_text_tools()

    message = message.lower()
    message = message.replace("n't", " not")
    message = re.sub(r"<.*?>", " ", message)
    message = re.sub(r"http\S+|www\S+", " ", message)
    message = re.sub(r"[^a-z\s]", " ", message)

    words = message.split()
    final_words = []

    for word in words:
        if word not in stop_words:
            final_words.append(stemmer.stem(word))

    return " ".join(final_words)


def predict_message(message, model_name):
    logistic, svm = load_models()
    clean_message = clean_text(message)

    if not clean_message:
        return None, None

    model = logistic if model_name == "Logistic Regression" else svm
    prediction = model.predict([clean_message])[0]

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([clean_message])[0]
        confidence = max(probabilities)

    return prediction, confidence


def render():
    st.header("SMS Spam Detector")

    st.write(
        "Enter a message and choose a model to check "
        "whether the message is Spam or Ham."
    )

    try:
        load_models()
    except Exception as e:
        st.error(f"Could not load the models: {e}")
        return

    model_name = st.selectbox(
        "Choose a model",
        ["Logistic Regression", "Linear SVM"]
    )

    message = st.text_area(
        "Enter your message",
        placeholder="Type your SMS message here..."
    )

    if st.button("Predict"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            try:
                prediction, confidence = predict_message(
                    message, model_name
                )

                if prediction is None:
                    st.warning("Please enter a valid message.")
                elif prediction == 1:
                    st.error("Spam")
                    st.write("This message was classified as Spam.")
                else:
                    st.success("Ham")
                    st.write("This message was classified as Ham.")

                if confidence is not None and prediction is not None:
                    st.metric(
                        "Prediction confidence",
                        f"{confidence:.2%}"
                    )

                if prediction is not None:
                    st.caption(f"Model used: {model_name}")

            except Exception as e:
                st.error(f"Prediction failed: {e}")
