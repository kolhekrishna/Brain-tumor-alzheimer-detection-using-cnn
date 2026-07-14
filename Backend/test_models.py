import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("=== Testing Brain Tumor Model ===")
bt_model_path = os.path.join(BASE_DIR, "b_tumor_model.h5")
bt_test_dir = os.path.join(BASE_DIR, "brain_tumer", "Testing")

try:
    bt_model = tf.keras.models.load_model(bt_model_path)
    print("Loaded BT model successfully.")
    
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    bt_test_gen = test_datagen.flow_from_directory(
        bt_test_dir, target_size=(224, 224), batch_size=32, class_mode='categorical', shuffle=False
    )
    
    loss, acc = bt_model.evaluate(bt_test_gen, steps=5)
    print(f"BT Model partial evaluation - Loss: {loss:.4f}, Accuracy: {acc:.4f}\n")
except Exception as e:
    print(f"Failed to test BT model: {e}\n")


print("=== Testing Alzheimer Model ===")
alz_model_path = os.path.join(BASE_DIR, "alzheimer_model.h5")
alz_data_dir = os.path.join(BASE_DIR, "alzhemer", "AugmentedAlzheimerDataset")

try:
    if os.path.exists(alz_model_path):
        alz_model = tf.keras.models.load_model(alz_model_path)
        print("Loaded Alzheimer model successfully.")
        
        alz_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            validation_split=0.2
        )
        alz_val_gen = alz_datagen.flow_from_directory(
            alz_data_dir, target_size=(224, 224), batch_size=32, class_mode='categorical', subset='validation', shuffle=False
        )
        
        loss, acc = alz_model.evaluate(alz_val_gen, steps=5)
        print(f"Alzheimer Model partial evaluation - Loss: {loss:.4f}, Accuracy: {acc:.4f}\n")
    else:
        print("Alzheimer model not found yet.")
except Exception as e:
    print(f"Failed to test Alzheimer model: {e}\n")
