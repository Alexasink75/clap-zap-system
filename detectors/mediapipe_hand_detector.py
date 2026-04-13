import cv2
import mediapipe as mp
import numpy as np

class MediaPipeHandDetector:

    def __init__(self):

        base_options = mp.tasks.BaseOptions(
            model_asset_path="models/hand_landmarker.task"
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2
        )

        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)


    def detect(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = self.detector.detect(mp_image)

        hands = []

        if result.hand_landmarks:

            for hand in result.hand_landmarks:

                hand_points = []

                for lm in hand:
                    # 🔥 FLATTEN (IMPORTANT FIX)
                    hand_points.append(lm.x)
                    hand_points.append(lm.y)
                    hand_points.append(lm.z)

                hands.append(hand_points)  # now shape = (63,)

        # draw landmarks (visual)
        if result.hand_landmarks:
            h, w, _ = frame.shape
            for hand in result.hand_landmarks:
                for lm in hand:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    cv2.circle(frame, (px, py), 4, (0,255,0), -1)

        return hands, frame