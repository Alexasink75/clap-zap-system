import sounddevice as sd
import numpy as np

class AudioClapDetector:

    def __init__(self, threshold=5):

        self.threshold = threshold
        self.clap = False

        self.stream = sd.InputStream(callback=self.callback)
        self.stream.start()

    def callback(self, indata, frames, time, status):

        volume = np.linalg.norm(indata)

        if volume > self.threshold:
            self.clap = True

    def detect(self):

        if self.clap:
            self.clap = False
            return True

        return False