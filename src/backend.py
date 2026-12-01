"""Use TensorFlow when available; otherwise use Keras 3 on Torch."""
import os, importlib.util
os.environ.setdefault('KERAS_BACKEND','tensorflow' if importlib.util.find_spec('tensorflow') else 'torch')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
import keras
