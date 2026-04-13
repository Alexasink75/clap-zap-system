from ultralytics import YOLO
import cv2

class YOLOBallDetector:

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO("yolov8n.pt")
        self.last_ball = None   # 🔥 NEW

    def detect(self, frame):

        results = self.model(frame, verbose=False, imgsz=320)

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])
                conf = float(box.conf[0])   # 🔥 NEW
                label = self.model.names[cls]

                if label == "sports ball" and conf > 0.4:

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    self.last_ball = (cx, cy)

                    return self.last_ball

        # 🔥 fallback (important)
        return self.last_ball