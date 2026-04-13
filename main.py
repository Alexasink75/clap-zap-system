import cv2
import time
import winsound

from detectors.mediapipe_hand_detector import MediaPipeHandDetector
from detectors.yolo_ball_detector import YOLOBallDetector

from logic.lstm_clap_detector import LSTMClapDetector as ClapDetector , detect_catch


from utils.trajectory import TrajectoryAnalyzer
from audio.audio_detector import AudioClapDetector
from utils.session_manager import SessionManager


# Initialize
hand_detector = MediaPipeHandDetector()
ball_detector = YOLOBallDetector()

clap_detector = ClapDetector()
trajectory = TrajectoryAnalyzer()

audio_detector = AudioClapDetector()
session = SessionManager()


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60)

print("Camera FPS:", cap.get(cv2.CAP_PROP_FPS))


# Variables
sequence_step = 0
status = "👉 Throw the ball"
ball_path = []
success_history = []

prev_time = 0
last_event_time = time.time()

prev_ball = None
ball_speed = 0

catch_counter = 0

display_status = ""
feedback = ""
feedback_timer = 0

score = 0
total_attempts = 0

prev_sequence_step = -1   # 🔥 FIX


while True:

    ret, frame = cap.read()
    if not ret:
        break

    # FPS
    curr_time = time.time()
    fps = int(1 / (curr_time - prev_time + 1e-5))
    prev_time = curr_time

    # Detect hands
    hands, frame = hand_detector.detect(frame)

    clap_motion = clap_detector.detect(hands)
    clap_sound = audio_detector.detect()

    # Ball
    ball = ball_detector.detect(frame)

    if ball is not None:
        ball_path.append(ball)

    if len(ball_path) > 20:
        ball_path.pop(0)

    # Speed
    if ball is not None and prev_ball is not None:
        dx = ball[0] - prev_ball[0]
        dy = ball[1] - prev_ball[1]
        ball_speed = int((dx**2 + dy**2) ** 0.5)

    prev_ball = ball

    traj_event = trajectory.update(ball)

    # Catch
    raw_catch = detect_catch(ball, hands)

    if raw_catch:
        catch_counter += 1
    else:
        catch_counter = 0

    catch = catch_counter > 3


    # =========================
    # SEQUENCE LOGIC
    # =========================

    current_time = time.time()

    if sequence_step == 0:
        status = "👉 Throw the ball"

    elif sequence_step == 1:
        status = "👏 Clap now!"

    elif sequence_step == 2:
        status = "🤲 Catch the ball!"

    elif sequence_step == 3:
        status = "🔊 Waiting for sound..."


    # 🔥 FIXED STEP 1 (IMPORTANT)
    if sequence_step == 0 and ball_speed > 10:
        sequence_step = 1
        last_event_time = current_time
        session.add_attempt()
        success_history.append(0)

    # STEP 2
    elif clap_motion and sequence_step == 1:
        sequence_step = 2
        last_event_time = current_time

    # STEP 3
    elif catch and sequence_step == 2:
        sequence_step = 3
        last_event_time = current_time

    # STEP 4
    elif sequence_step == 3 and clap_sound:
        session.add_rep()
        score += 10
        total_attempts += 1

        sequence_step = 0
        success_history[-1] = 1

        feedback = "✅ PERFECT!"
        feedback_timer = time.time()

        winsound.Beep(1000, 300)

        print("Repetition:", session.reps)


    # Timeout reset
    if sequence_step != 0 and current_time - last_event_time > 8:
        sequence_step = 0
        status = "Reset (Timeout)"


    # 🔥 FIXED FAIL FEEDBACK (ONLY ONCE)
    if sequence_step == 0 and prev_sequence_step != 0:
        if len(success_history) > 0 and success_history[-1] == 0:
            total_attempts += 1
            feedback = "❌ MISSED"
            feedback_timer = time.time()


    prev_sequence_step = sequence_step


    # STATUS SMOOTHING
    if status != "":
        display_status = status


    # =========================
    # DISPLAY
    # =========================



    cv2.putText(frame, f"Reps: {session.reps}", (30,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Status: {display_status}", (30,80),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.putText(frame, f"FPS: {fps}", (30,120),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

# Feedback
    if time.time() - feedback_timer < 2:
        cv2.putText(frame, feedback, (200,150),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,255), 3)

    cv2.putText(frame, f"Speed: {ball_speed}", (30,160),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)

# 🔥 DEBUG INFO (VERY IMPORTANT)
    cv2.putText(frame, f"STEP: {sequence_step}", (30,200),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,255), 2)

    cv2.putText(frame, f"CLAP: {clap_motion}", (30,230),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.putText(frame, f"CATCH: {catch}", (30,260),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)

    cv2.imshow("Clap Zap System", frame)
    if cv2.waitKey(1) == 27:
            break


session.save_session()
cap.release()
cv2.destroyAllWindows()