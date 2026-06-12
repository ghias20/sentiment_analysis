import streamlit as st
import tensorflow as tf
import pickle

from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------
# LOAD MODEL
# ---------------------------------------

model = tf.keras.models.load_model("models/sentiment_model.keras", compile=False)

# ---------------------------------------
# LOAD WORD INDEX
# ---------------------------------------

with open("models/word_index.pkl", "rb") as f:
    word_index = pickle.load(f)

# ---------------------------------------
# PARAMETERS
# ---------------------------------------

MAX_LENGTH = 200

# ---------------------------------------
# TEXT ENCODER
# ---------------------------------------


def encode_review(text):

    words = text.lower().split()

    sequence = []

    for word in words:
        if word in word_index:
            sequence.append(word_index[word] + 3)

    return sequence


# ---------------------------------------
# PAGE
# ---------------------------------------

st.set_page_config(page_title="Sentiment Analysis", layout="centered")

st.title("Sentiment Analysis using LSTM")

st.write("Enter a movie review and predict sentiment.")

review = st.text_area("Movie Review")

# ---------------------------------------
# PREDICTION
# ---------------------------------------

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review.")

    else:
        sequence = encode_review(review)

        padded = pad_sequences([sequence], maxlen=MAX_LENGTH)

        prediction = model.predict(padded, verbose=0)

        score = float(prediction[0][0])

        st.write(f"Confidence Score : {score:.4f}")

        if score > 0.5:
            st.success("Positive Review 😊")

        else:
            st.error("Negative Review 😞")
