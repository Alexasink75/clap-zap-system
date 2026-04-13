import json
import time

class SessionManager:

    def __init__(self):
        self.reps = 0
        self.attempts = 0
        self.history = []
        self.start_time = time.time()

    def add_attempt(self):
        self.attempts += 1

    def add_rep(self):
        self.reps += 1
        self.history.append(self.reps)

    def get_accuracy(self):
        if self.attempts == 0:
            return 0
        return round((self.reps / self.attempts) * 100, 2)

    def save_session(self):

        data = {
            "total_reps": self.reps,
            "attempts": self.attempts,
            "accuracy": self.get_accuracy(),
            "duration_sec": int(time.time() - self.start_time)
        }

        with open("session_data.json", "w") as f:
            json.dump(data, f, indent=4)

        print("Session saved!")