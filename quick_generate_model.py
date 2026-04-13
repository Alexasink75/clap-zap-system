import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.utils import to_categorical
import os

# Create folders if not exist
os.makedirs("models", exist_ok=True)

# -----------------------------
# 1. Generate Fake Data
# -----------------------------
# 100 samples, 30 frames, 63 features
X = np.random.rand(100, 30, 63)

# Labels: 0 = clap, 1 = zap
y = np.random.randint(0, 2, 100)

# Save raw labels
np.save("y_hand.npy", y)

# One-hot encode
y = to_categorical(y)

# Save input data
np.save("X_hand.npy", X)

print("✅ X_hand.npy and y_hand.npy generated")

# -----------------------------
# 2. Build Model
# -----------------------------
model = Sequential()
model.add(LSTM(64, input_shape=(30, 63)))
model.add(Dense(32, activation='relu'))
model.add(Dense(2, activation='softmax'))

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# 3. Train (FAST)
# -----------------------------
model.fit(X, y, epochs=3, batch_size=8)

# -----------------------------
# 4. Save Model
# -----------------------------
model.save("models/clap_lstm_model.h5")

print("✅ Model saved as clap_lstm_model.h5")