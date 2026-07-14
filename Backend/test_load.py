import tensorflow as tf
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BT_MODEL_PATH = os.path.join(BASE_DIR, "b_tumor_model.h5")

try:
    bt_model = tf.keras.models.load_model(BT_MODEL_PATH, compile=False)
    print("Successfully loaded b_tumor_model")
except Exception as e:
    print(f"Failed to load bt_model: {e}")

ALZ_MODEL_PATH = os.path.join(BASE_DIR, "alzheimer_model.h5")

try:
    alz_model = tf.keras.models.load_model(ALZ_MODEL_PATH, compile=False)
    print("Successfully loaded alz_model")
except Exception as e:
    print(f"Failed to load alz_model: {e}")
