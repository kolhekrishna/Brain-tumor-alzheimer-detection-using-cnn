import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import os

# Load SavedModel correctly
base_dir = os.path.dirname(os.path.abspath(__file__))
model = tf.saved_model.load(os.path.join(base_dir, "brain_tumor_model"))

# Get serving function
infer = model.signatures["serving_default"]

# Class names (must match folder names exactly)
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

# Test image path
img_path = "F:\Testing\pituitary_tumor\image(35).jpg"  # change this

# Load image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = preprocess_input(img_array)

# Convert to tensor
img_tensor = tf.convert_to_tensor(img_array)

# Predict
prediction = infer(img_tensor)
prediction = list(prediction.values())[0].numpy()

predicted_class = class_names[np.argmax(prediction)]

print("Prediction:", predicted_class)
print("Confidence:", np.max(prediction))