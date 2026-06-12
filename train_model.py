import tensorflow as tf
import pickle

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ---------------------------------------
# PARAMETERS
# ---------------------------------------

MAX_WORDS = 10000
MAX_LENGTH = 200

# ---------------------------------------
# LOAD DATASET
# ---------------------------------------

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=MAX_WORDS)

# ---------------------------------------
# SAVE WORD INDEX
# ---------------------------------------

word_index = imdb.get_word_index()

with open("models/word_index.pkl", "wb") as f:
    pickle.dump(word_index, f)

# ---------------------------------------
# PADDING
# ---------------------------------------

X_train = pad_sequences(X_train, maxlen=MAX_LENGTH)

X_test = pad_sequences(X_test, maxlen=MAX_LENGTH)

# ---------------------------------------
# MODEL
# ---------------------------------------

model = Sequential(
    [
        Input(shape=(MAX_LENGTH,)),
        Embedding(input_dim=MAX_WORDS, output_dim=64),
        LSTM(units=64),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ]
)

# ---------------------------------------
# COMPILE
# ---------------------------------------

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# ---------------------------------------
# EARLY STOPPING
# ---------------------------------------

early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

# ---------------------------------------
# TRAIN
# ---------------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
)

# ---------------------------------------
# EVALUATE
# ---------------------------------------

loss, accuracy = model.evaluate(X_test, y_test)

print(f"Test Accuracy : {accuracy:.4f}")

# ---------------------------------------
# SAVE MODEL
# ---------------------------------------

model.save("models/sentiment_model.keras")

print("Model Saved Successfully")
