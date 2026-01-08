# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 10:36:36 2025

@author: naval
"""

import csv
import json
from PyQt5.QtWidgets import QFileDialog, QMessageBox


def save_tracking_csv(widget, tracking_data):
    save_path, _ = QFileDialog.getSaveFileName(
        widget, "Save CSV", "tracking.csv", "CSV Files (*.csv)"
    )
    if not save_path:
        return

    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["TrackID", "x1", "y1", "x2", "y2"])

        for item in tracking_data:
            writer.writerow([item["id"]] + item["bbox"])

    QMessageBox.information(widget, "Saved", "CSV exported successfully!")


def save_tracking_json(widget, tracking_data):
    save_path, _ = QFileDialog.getSaveFileName(
        widget, "Save JSON", "tracking.json", "JSON Files (*.json)"
    )
    if not save_path:
        return

    with open(save_path, "w") as f:
        json.dump(tracking_data, f, indent=4)

    QMessageBox.information(widget, "Saved", "JSON exported successfully!")
