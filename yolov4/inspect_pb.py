# -*- coding: utf-8 -*-
"""
Created on Thu Jun  5 07:16:47 2025

@author: naval
"""

import tensorflow as tf

def inspect_pb_model(pb_file):
    with tf.compat.v1.gfile.GFile(pb_file, "rb") as f:
        graph_def = tf.compat.v1.GraphDef()
        graph_def.ParseFromString(f.read())

    for node in graph_def.node:
        print(f"Name: {node.name} | Op: {node.op}")

inspect_pb_model("D:\VI Sem Notes\Major Project\Object Detection and Tracking Using YOLO & SORT\yolov4")
