import os
import numpy as np
from audio.audio_preprocess import extract_features

def load_dataset(dataset_path):

    X = []
    y = []

    for label in ["clap", "noise"]:

        folder = os.path.join(dataset_path, label)

        for file in os.listdir(folder):

            path = os.path.join(folder, file)

            features = extract_features(path)

            X.append(features)

            if label == "clap":
                y.append(1)
            else:
                y.append(0)

    return np.array(X), np.array(y)