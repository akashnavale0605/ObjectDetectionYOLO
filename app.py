import sys
import os
import threading
import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QFileDialog,
    QVBoxLayout, QHBoxLayout, QMessageBox, QGraphicsDropShadowEffect,
    QProgressBar, QFrame
)
from PyQt5.QtGui import QImage, QPixmap, QColor
from PyQt5.QtCore import Qt

from main import run_detection


class DetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Object Detection and Tracking Dashboard")
        self.setGeometry(200, 40, 980, 780)

        self.running = False

        self.apply_modern_style()
        self.build_ui()

    
    def apply_modern_style(self):
        self.setStyleSheet("""
            QWidget {
                background-color: #eef1f5;
                font-family: 'Segoe UI', sans-serif;
                color: #2c2c2c;
            }

            /* Neumorphic Buttons */
            QPushButton {
                background-color: #f7f8fa;
                border: none;
                border-radius: 16px;
                padding: 14px 24px;
                font-size: 18px;
                font-weight: 600;
                box-shadow: 8px 8px 16px #d2d5dd,
                            -8px -8px 16px #ffffff;
            }

            QPushButton:hover {
                background-color: #ffffff;
                box-shadow: 4px 4px 10px #c8ccd4,
                            -4px -4px 10px #ffffff;
            }

            QPushButton:pressed {
                background-color: #e6e8eb;
                box-shadow: inset 4px 4px 10px #c9ccd3,
                            inset -4px -4px 10px #ffffff;
            }

            QLabel#header {
                font-size: 26px;
                font-weight: 800;
                color: #2e2e2e;
                padding: 12px;
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0f70ff,
                    stop:1 #4a9fff
                );
                color: white;
                border-radius: 14px;
            }

            #VideoFrame {
                background-color: black;
                border-radius: 18px;
            }

            QProgressBar {
                height: 18px;
                background-color: #dfe3e8;
                border-radius: 9px;
            }

            QProgressBar::chunk {
                background-color: #0f70ff;
                border-radius: 9px;
            }
        """)

    # ---------------------------------------------------------
    # UI BUILD
    # ---------------------------------------------------------
    def build_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        # ---------------- HEADER ----------------
        header = QLabel("Object Detection and Tracking Dashboard")
        header.setObjectName("header")
        header.setAlignment(Qt.AlignCenter)
        layout.addWidget(header)

        # ---------------- VIDEO FRAME ----------------
        frame_container = QFrame()
        frame_container.setObjectName("VideoFrame")

        frame_shadow = QGraphicsDropShadowEffect()
        frame_shadow.setBlurRadius(40)
        frame_shadow.setXOffset(0)
        frame_shadow.setYOffset(4)
        frame_shadow.setColor(QColor(0, 0, 0, 140))
        frame_container.setGraphicsEffect(frame_shadow)

        frame_layout = QVBoxLayout()
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("border-radius: 18px;")
        frame_layout.addWidget(self.video_label)
        frame_container.setLayout(frame_layout)

        layout.addWidget(frame_container, stretch=5)

        # ---------------- PROGRESS + LOADING ----------------
        self.loading_text = QLabel("⏳ Processing… Please wait")
        self.loading_text.setAlignment(Qt.AlignCenter)
        self.loading_text.setStyleSheet("font-size: 18px; font-weight: 600; color: #444;")
        self.loading_text.hide()
        layout.addWidget(self.loading_text)

        self.progress_bar = QProgressBar()
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)

        # ---------------- BUTTONS ----------------
        buttons = QHBoxLayout()
        buttons.setSpacing(15)

        self.btn_webcam = QPushButton("📷 Webcam")
        self.btn_webcam.clicked.connect(self.start_webcam)

        self.btn_upload = QPushButton("📁 Upload Video")
        self.btn_upload.clicked.connect(self.upload_video)

        self.btn_stop = QPushButton("⏹ Stop")
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_stop.setEnabled(False)

        self.btn_save = QPushButton("⬇️ Download")
        self.btn_save.clicked.connect(self.save_output)
        self.btn_save.setEnabled(False)

        buttons.addWidget(self.btn_webcam)
        buttons.addWidget(self.btn_upload)
        buttons.addWidget(self.btn_stop)
        buttons.addWidget(self.btn_save)

        layout.addLayout(buttons, stretch=1)

        self.setLayout(layout)

   
    def frame_callback(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)

        pix = pix.scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )

        self.video_label.setPixmap(pix)

   
    def start_webcam(self):
        self.start_loading()

        self.btn_stop.setEnabled(True)
        self.btn_save.setEnabled(False)

        thread = threading.Thread(
            target=run_detection,
            args=(True, None, self.frame_callback)
        )
        thread.start()

    # ---------------------------------------------------------
    # UPLOAD VIDEO
    # ---------------------------------------------------------
    def upload_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", "", "Video Files (*.mp4 *.avi *.mov)"
        )
        if not path:
            return

        self.start_loading()
        self.progress_bar.show()
        self.btn_stop.setEnabled(True)
        self.btn_save.setEnabled(True)

        thread = threading.Thread(
            target=run_detection,
            args=(False, path, self.frame_callback)
        )
        thread.start()

    # ---------------------------------------------------------
    # STOP
    # ---------------------------------------------------------
    def stop_detection(self):
        os._exit(0)

    # ---------------------------------------------------------
    # SAVE OUTPUT
    # ---------------------------------------------------------
    def save_output(self):
        if not os.path.exists("out.mp4"):
            QMessageBox.warning(self, "Not Found", "No output video found.")
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save Output", "Processed.mp4", "MP4 Files (*.mp4)"
        )

        if save_path:
            os.replace("out.mp4", save_path)
            QMessageBox.information(self, "Done", "Video saved successfully!")

    # ---------------------------------------------------------
    # LOADING / PROGRESS UI
    # ---------------------------------------------------------
    def start_loading(self):
        self.loading_text.show()
        self.progress_bar.show()

    def stop_loading(self):
        self.loading_text.hide()
        self.progress_bar.hide()


# ---------------------------------------------------------
# RUN APP
# ---------------------------------------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = DetectionApp()
    win.show()
    sys.exit(app.exec_())
