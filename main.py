# -*- coding: utf-8 -*-
"""
Final main.py for YOLOv11 + DeepSORT
GUI READY VERSION with STOP FLAG
"""

import os
import random
import time
import cv2
from ultralytics import YOLO
from tracker import Tracker

# -----------------------------
# GLOBALS FOR GUI
# -----------------------------
choice = None
passed_video_path = None
running_from_gui = False
stop_requested = False      # <-- STOP FLAG


# -----------------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------------
def main(frame_callback=None):
    global choice, passed_video_path, running_from_gui, stop_requested

    # GUI mode ON if callback exists
    running_from_gui = frame_callback is not None

    # -----------------------------
    # INPUT HANDLING
    # -----------------------------
    if choice is None:  # Terminal run
        print("Select input source:")
        print("1. Webcam")
        print("2. Video file")
        choice = input("Enter 1 or 2: ")

    if choice.strip() == "1":
        use_webcam = True
        video_path = None

    elif choice.strip() == "2":
        use_webcam = False

        if passed_video_path is not None:
            video_path = passed_video_path    # GUI value
        else:
            video_path = input("Enter video file path: ").strip()

        if not os.path.exists(video_path):
            print(f"❌ Video file not found: {video_path}")
            return

    else:
        print("❌ Invalid choice. Exiting.")
        return

    # -----------------------------------------------------
    # Setup Video Capture
    # -----------------------------------------------------
    video_out_path = os.path.join('.', 'out.mp4')

    cap = cv2.VideoCapture(0 if use_webcam else video_path)
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read source.")
        return

    # Video output only for file mode
    if not use_webcam:
        cap_out = cv2.VideoWriter(
            video_out_path,
            cv2.VideoWriter_fourcc(*'MP4V'),
            cap.get(cv2.CAP_PROP_FPS),
            (frame.shape[1], frame.shape[0])
        )

    # -----------------------------------------------------
    # Load YOLO
    # -----------------------------------------------------
    yolo = YOLO("yolo11x.pt")
    print("✅ YOLOv11x model loaded")

    tracker = Tracker()
    colors = [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in range(500)]

    window_name = "YOLOv11x + DeepSORT"
    fullscreen = False

    # -----------------------------------------------------
    # Main Loop
    # -----------------------------------------------------
    try:
        while ret and not stop_requested:     # <-- Stop loop safely
            start = time.time()
            results = yolo(frame, verbose=False)
            detections = []

            # YOLO detection parsing
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    detections.append([x1, y1, x2, y2, conf, cls_id])

            # DeepSORT tracking
            tracker.update(frame, [d[:5] for d in detections])

            # Draw tracking boxes
            for trk in tracker.tracks:
                x1, y1, x2, y2 = map(int, trk.bbox)
                tid = trk.track_id
                color = colors[tid % len(colors)]

                obj_name, conf = "Unknown", 0
                for d in detections:
                    if abs(x1 - d[0]) < 20 and abs(y1 - d[1]) < 20:
                        obj_name = yolo.names[d[5]]
                        conf = d[4]
                        break

                label = f"{obj_name} {conf*100:.1f}% ID:{tid}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # FPS overlay
            fps = 1.0 / (time.time() - start)
            cv2.putText(frame, f"FPS: {fps:.2f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # -----------------------------
            # DISPLAY LOGIC
            # -----------------------------
            if running_from_gui:
                frame_callback(frame)   # Send frame to GUI

            else:
                # Terminal mode
                if use_webcam:
                    cv2.imshow(window_name, frame)
                    key = cv2.waitKey(1) & 0xFF

                    if key == ord('q'):
                        break
                    elif key == ord('f'):
                        fullscreen = not fullscreen
                        if fullscreen:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                        else:
                            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                else:
                    cap_out.write(frame)

            # Next frame
            ret, frame = cap.read()

    except Exception as e:
        print("❌ Error:", e)

    finally:
        if cap.isOpened():
            cap.release()

        if not use_webcam:
            cap_out.release()

        if not running_from_gui:
            cv2.destroyAllWindows()

        print("✅ Processing completed.")


# -----------------------------------------------------
# FUNCTION FOR GUI TO CALL THIS MAIN
# -----------------------------------------------------
def run_detection(use_webcam=True, video_path=None, frame_callback=None):
    global choice, passed_video_path, stop_requested

    stop_requested = False     # Reset stop flag each run

    if use_webcam:
        choice = "1"
        passed_video_path = None
    else:
        choice = "2"
        passed_video_path = video_path

    main(frame_callback)


# -----------------------------------------------------
# Standalone terminal run
# -----------------------------------------------------
if __name__ == "__main__":
    main()
