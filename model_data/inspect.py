# -*- coding: utf-8 -*-
"""
Created on Thu Jun  5 07:53:13 2025

@author: naval
"""

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

from tensorflow.python.platform import gfile

model_filename = 'mars-small128.pb'

with tf.Graph().as_default() as graph:
    with gfile.FastGFile(model_filename, 'rb') as f:
        graph_def = tf.GraphDef()
        graph_def.ParseFromString(f.read())
        tf.import_graph_def(graph_def, name='net')
        for op in graph.get_operations():
            print(op.name)
