import tensorflow as tf
import numpy as np
import sounddevice as sd
import librosa

model = tf.keras.models.load_model("clap_audio_model.h5")

def detect_clap():

    audio = sd.rec(int(22050*1),samplerate=22050,channels=1)
    sd.wait()

    audio = audio.flatten()

    mel = librosa.feature.melspectrogram(y=audio,sr=22050,n_mels=64)

    mel = librosa.power_to_db(mel)

    mel = mel[np.newaxis,...,np.newaxis]

    prediction = model.predict(mel)

    if prediction > 0.5:
        return True
    else:
        return False