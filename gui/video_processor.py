# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 10:34:10 2025

@author: naval
"""

import cv2
import os
import time
from ultralytics import YOLO
from tracker import Tracker


def process_video(video_path, progress_callback=None):
    out_path = "processed_output.mp4"

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        return None, None

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"MP4V"),
        cap.get(cv2.CAP_PROP_FPS),
        (frame.shape[1], frame.shape[0])
    )

    model = YOLO("yolo11x.pt")
    tracker = Tracker()
    tracking_log = []

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed_frames = 0

    while ret:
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
            track_id = track.track_id

            tracking_log.append({
                "id": track_id,
                "bbox": [x1, y1, x2, y2]
            })

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

        writer.write(frame)

        processed_frames += 1
        if progress_callback:
            progress_callback(int((processed_frames / frame_count) * 100))

        ret, frame = cap.read()

    cap.release()
    writer.release()

    if progress_callback:
        progress_callback(100)

    return out_path, tracking_log
