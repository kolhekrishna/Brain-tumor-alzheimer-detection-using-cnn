import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
test_dir = os.path.join(BASE_DIR, "brain_tumer", "Testing")

test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_generator = test_datagen.flow_from_directory(
    test_dir, target_size=(224,224), batch_size=32, class_mode='categorical'
)

print("Loading saved model...")
try:
    model = tf.saved_model.load(os.path.join(BASE_DIR, "brain_tumor_model"))
    infer = model.signatures["serving_default"]

    correct = 0
    total = 0

    print("Evaluating...")
    for i in range(min(5, len(test_generator))): # Check 5 batches
        x, y = test_generator[i]
        pred = infer(tf.constant(x))
        pred_vals = list(pred.values())[0].numpy()
        
        pred_classes = np.argmax(pred_vals, axis=1)
        true_classes = np.argmax(y, axis=1)
        
        correct += np.sum(pred_classes == true_classes)
        total += len(true_classes)

    print(f"Brain Tumor Model Accuracy on subset: {correct/total:.2f}")
except Exception as e:
    print(f"Failed to load or evaluate model: {e}")
