# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 20:08:01 2025

@author: naval
"""

# -*- coding: utf-8 -*-
"""
Upgraded main.py — YOLOv11 + DeepSORT + Export + Overlays

New Features:
1. Exports tracking results to CSV and JSON.
2. Adds consistent bounding box colors by class.
3. Displays class name, confidence, and tracking ID on the frame.
4. FPS counter overlay (optimized).
5. Fullscreen toggle with 'f' and quit with 'q'.
"""

import os
import cv2
import csv
import json
import time
import random
from ultralytics import YOLO
from tracker import Tracker
from datetime import datetime

# ============================
# Setup: Input source
# ============================
print("Select input source:")
print("1. Webcam")
print("2. Video file")
choice = input("Enter 1 or 2: ")

if choice.strip() == "1":
    use_webcam = True
    video_path = None
elif choice.strip() == "2":
    use_webcam = False
    video_path = input("Enter video file path (e.g., ./data/people.mp4): ").strip()
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        exit()
else:
    print("❌ Invalid choice. Exiting.")
    exit()

# ============================
# Output setup
# ============================
out_dir = "./exports"
os.makedirs(out_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_path = os.path.join(out_dir, f"tracks_{timestamp}.csv")
json_path = os.path.join(out_dir, f"tracks_{timestamp}.json")

csv_file = open(csv_path, 'w', newline='', encoding='utf-8')
csv_writer = csv.writer(csv_file)
csv_writer.writerow(['frame', 'time_ms', 'track_id', 'class', 'conf', 'x1', 'y1', 'x2', 'y2'])
json_buffer = []

video_out_path = os.path.join(out_dir, f'output_{timestamp}.mp4')

cap = cv2.VideoCapture(0 if use_webcam else video_path)
ret, frame = cap.read()
if not ret:
    print("❌ Failed to read video/webcam. Check source.")
    exit()

if not use_webcam:
    cap_out = cv2.VideoWriter(
        video_out_path,
        cv2.VideoWriter_fourcc(*'MP4V'),
        cap.get(cv2.CAP_PROP_FPS),
        (frame.shape[1], frame.shape[0])
    )

# ============================
# Model + Tracker Initialization
# ============================
yolo = YOLO("yolo11x.pt")
print("✅ YOLOv11x model loaded")

tracker = Tracker()
class_names = yolo.names
colors = {name: (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
          for name in class_names.values()}

fullscreen = False
window_name = "YOLOv11x + DeepSORT (Upgraded)"

# ============================
# Main Loop
# ============================
try:
    frame_id = 0
    while ret:
        start_time = time.time()
        results = yolo(frame, verbose=False)
        detections = []

        # Collect YOLO detections
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                detections.append([x1, y1, x2, y2, conf, cls_id])

        # Update DeepSORT tracker
        tracker.update(frame, [d[:5] for d in detections])

        # Draw detections + Export results
        now_ms = int(time.time() * 1000)
        for track in tracker.tracks:
            x1, y1, x2, y2 = map(int, track.bbox)
            track_id = track.track_id

            # Match with class
            obj_name, conf = "Unknown", 0
            for d in detections:
                if abs(x1 - d[0]) < 20 and abs(y1 - d[1]) < 20:
                    obj_name = class_names[d[5]]
                    conf = d[4]
                    break

            # Bounding box color per class
            color = colors.get(obj_name, (0, 255, 0))
            label = f"{obj_name} {conf*100:.1f}% ID:{track_id}"

            # Draw box & label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + 180, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            # Save to CSV + JSON
            csv_writer.writerow([frame_id, now_ms, track_id, obj_name, round(conf, 4),
                                 x1, y1, x2, y2])
            json_buffer.append({
                "frame": frame_id,
                "time_ms": now_ms,
                "track_id": track_id,
                "class": obj_name,
                "conf": conf,
                "bbox": [x1, y1, x2, y2]
            })

        # FPS Overlay
        fps = 1.0 / (time.time() - start_time)
        cv2.putText(frame, f"FPS: {fps:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # Display or save frame
        if use_webcam:
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('f'):
                fullscreen = not fullscreen
                mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, mode)
        else:
            cap_out.write(frame)

        ret, frame = cap.read()
        frame_id += 1

except Exception as e:
    print("❌ Error occurred:", e)

finally:
    # Safe cleanup
    if cap.isOpened():
        cap.release()
    if not use_webcam:
        cap_out.release()
    csv_file.close()

    # Write JSON file
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_buffer, f, indent=2)

    cv2.destroyAllWindows()
    print(f"✅ Processing completed. Exports saved:")
    print(f"📄 CSV: {csv_path}")
    print(f"📄 JSON: {json_path}")
