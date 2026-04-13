class TrajectoryAnalyzer:

    def __init__(self):

        self.history = []

    def update(self, ball):

        if ball is None:
            return None

        y = ball[1]

        self.history.append(y)

        if len(self.history) > 10:
            self.history.pop(0)

        if len(self.history) < 5:
            return None

        if self.history[0] > self.history[2] < self.history[4]:
            return "apex"

        return None