import cv2
import numpy as np
from detectors.mediapipe_hand_detector import MediaPipeHandDetector

detector = MediaPipeHandDetector()

X = []
y = []

cap = cv2.VideoCapture(0)

print("Press C for CLAP data")
print("Press N for NO-CLAP data")
print("Press Q to quit")

label = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hands, frame = detector.detect(frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        label = 1
        print("Recording CLAP...")

    elif key == ord('n'):
        label = 0
        print("Recording NO CLAP...")

    elif key == ord('q'):
        break

    if hands and label is not None:
        data = np.array(hands[0]).flatten()

        if len(data) == 2:  # only wrist
            data = np.tile(data, 63//2)

        X.append(data)
        y.append(label)

    cv2.imshow("Collect Data", frame)

cap.release()
cv2.destroyAllWindows()

X = np.array(X)
y = np.array(y)

np.save("X_hand.npy", X)
np.save("y_hand.npy", y)

print("✅ Real dataset saved!")