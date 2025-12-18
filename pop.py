import mediapipe as mp
import tensorflow as tf
import google.protobuf
print("Python:", __import__("sys").executable)
print("MediaPipe:", mp.__version__)
print("TensorFlow:", tf.__version__)
print("Protobuf:", google.protobuf.__version__)