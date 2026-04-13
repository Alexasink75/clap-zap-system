import numpy as np

import numpy as np

X = []
y = []

# CLAP (fast motion)
for _ in range(200):
    seq = np.random.rand(30, 63) * 0.5
    seq += np.linspace(0, 1, 30).reshape(-1,1) * 1.0
    X.append(seq)
    y.append(1)

# NO CLAP (very small movement)
for _ in range(200):
    seq = np.random.rand(30, 63) * 0.05
    X.append(seq)
    y.append(0)

X = np.array(X)
y = np.array(y)

np.save("X_hand.npy", X)
np.save("y_hand.npy", y)

print("✅ Better dataset generated!")