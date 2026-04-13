import numpy as np
import tensorflow as tf

# Load data
X = np.load("X_hand.npy")
y = np.load("y_hand.npy")

print("Original shape:", X.shape)

# 🔥 CREATE SEQUENCES (WINDOW OF 30 FRAMES)
sequence_length = 30

X_seq = []
y_seq = []

for i in range(len(X) - sequence_length):
    X_seq.append(X[i:i+sequence_length])
    y_seq.append(y[i+sequence_length])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

print("New shape:", X_seq.shape)

# MODEL
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30, 63)),

    tf.keras.layers.LSTM(64, return_sequences=True),
    tf.keras.layers.LSTM(32),

    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# TRAIN
model.fit(X_seq, y_seq, epochs=10, batch_size=8)

# SAVE
model.save("models/clap_lstm_model.h5")

print("✅ Model trained successfully!")