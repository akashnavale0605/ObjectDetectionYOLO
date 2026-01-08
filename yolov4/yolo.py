# -*- coding: utf-8 -*-
"""
Modified YOLOv4 class
- Higher input resolution (608x608) for better accuracy
- Tunable confidence & NMS thresholds
- Auto CUDA fallback (uses GPU if available, otherwise CPU)
"""

import cv2
import numpy as np

class YOLOv4:
    def __init__(self, cfg_file, weights_file, names_file):
        self.cfg_file = cfg_file
        self.weights_file = weights_file
        self.names_file = names_file
        self.classes = self._load_class_names()
        self.net = self._load_model()

    def _load_class_names(self):
        with open(self.names_file, 'r') as f:
            return [line.strip() for line in f.readlines()]

    def _load_model(self):
        net = cv2.dnn.readNetFromDarknet(self.cfg_file, self.weights_file)

        # Try CUDA, else CPU fallback
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            print("✅ Using GPU (CUDA) for YOLOv4 inference")
        except Exception as e:
            print("⚠️ CUDA backend not available, switching to CPU. Error:", str(e))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            print("✅ Using CPU for YOLOv4 inference")

        return net

    def predict(self, image, conf_threshold=0.4, nms_threshold=0.3, input_size=(608, 608)):
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1/255.0, input_size, swapRB=True, crop=False)
        self.net.setInput(blob)
        output_layers = self.net.getUnconnectedOutLayersNames()

        try:
            outputs = self.net.forward(output_layers)
        except cv2.error as e:
            print("❌ Forward pass failed! Falling back to CPU...")
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            outputs = self.net.forward(output_layers)

        boxes, confidences, class_ids = [], [], []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > conf_threshold:
                    center_x, center_y, w, h = detection[0:4] * np.array([width, height, width, height])
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    boxes.append([x, y, int(w), int(h)])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)

        final_boxes, final_confidences, final_class_ids = [], [], []
        if len(indices) > 0:
            for i in indices.flatten():
                box = boxes[i]
                final_boxes.append([box[0], box[1], box[0] + box[2], box[1] + box[3]])
                final_confidences.append(confidences[i])
                final_class_ids.append(class_ids[i])

        return final_boxes, final_confidences, final_class_ids, len(final_boxes)
