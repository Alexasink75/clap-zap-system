import numpy as np
import tensorflow as tf
import os
import time
import math

class LSTMClapDetector:

    def __init__(self):

        model_path = "models/clap_lstm_model.h5"

        if not os.path.exists(model_path):
            print("⚠️ Model not found!")
            self.model = None
        else:
            self.model = tf.keras.models.load_model(model_path)
            print("✅ LSTM Model Loaded!")

        self.sequence = []
        self.last_clap_time = 0

    def detect(self, hands):

        if self.model is None:
            return False

        if hands is None or len(hands) == 0:
            return False

        # flatten landmarks
        current = np.array(hands[0])

        # 🔥 FORCE CORRECT SHAPE (63)
        if current.shape == (21, 3):
            current = current.flatten()

        elif current.shape == (21, 2):
            # pad with zeros for z
            z = np.zeros((21, 1))
            current = np.concatenate([current, z], axis=1).flatten()

        else:
            return False
        
        print("Input shape:", current.shape)

        # normalize
        if np.max(current) != 0:
            current = current / np.max(current)

        # store sequence
        self.sequence.append(current)

        # keep last 30 frames only
        if len(self.sequence) > 30:
            self.sequence.pop(0)

        if len(self.sequence) < 20:
            return False

        seq = np.array(self.sequence).reshape(1, 30, -1)

        pred = self.model.predict(seq, verbose=0)[0][0]

        print(f"Prediction: {pred:.3f}")

        # cooldown
        current_time = time.time()

        if pred > 0.4 and (current_time - self.last_clap_time > 0.7):
            self.last_clap_time = current_time
            return True

        return False
    import math

def detect_catch(ball, hands):

    if ball is None or hands is None or len(hands) == 0:
        return False

    bx, by = ball

    for hand in hands:
        x, y = hand

        dist = ((bx - x)**2 + (by - y)**2) ** 0.5

        if dist < 140:   # increased range
            return True

    return False