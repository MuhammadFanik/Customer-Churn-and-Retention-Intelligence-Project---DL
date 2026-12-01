import tensorflow as tf
import numpy as np
import pandas as pd
import sklearn
import fastapi

print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)

print("\nAvailable devices:")
print(tf.config.list_physical_devices())

# Create a small tensor
tensor = tf.constant([[1.0, 2.0], [3.0, 4.0]])

print("\nTensor:")
print(tensor)

# Perform a simple TensorFlow operation
result = tf.reduce_sum(tensor)

print("\nSum:")
print(result.numpy())
