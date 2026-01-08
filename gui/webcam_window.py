# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 10:34:43 2025

@author: naval
"""

import cv2
import time
from ultralytics import YOLO
from tracker import Tracker


def start_webcam():
    cap = cv2.VideoCapture(0)
    model = YOLO("yolo11x.pt")
    tracker = Tracker()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        detections = []

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                detections.append([x1, y1, x2, y2, conf, cls_id])

        tracker.update(frame, [d[:5] for d in detections])

        for track in tracker.tracks:
            x1, y1, x2, y2 = map(int, track.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 50, 50), 2)
            cv2.putText(frame, f"ID:{track.track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 50, 50), 2)

        cv2.imshow("Webcam - YOLOv11 + DeepSORT", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
