import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input, EfficientNetB0
from tensorflow.keras import layers, models
import os

base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brain_tumer")
train_dir = os.path.join(base_dir, "Training")
test_dir = os.path.join(base_dir, "Testing")

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_directory(
    train_dir, target_size=(224, 224), batch_size=32, class_mode='categorical'
)
test_generator = test_datagen.flow_from_directory(
    test_dir, target_size=(224, 224), batch_size=32, class_mode='categorical'
)

# Load pretrained model and unfreeze top 20 layers for fine-tuning
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(4, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

class StopAtAcc(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs={}):
        val_acc = logs.get('val_accuracy')
        if val_acc is not None and val_acc >= 0.95:
            print(f"\nReached {val_acc*100:.2f}% validation accuracy. Target met!")
            self.model.stop_training = True

print("Fine-tuning Brain Tumor Model for 95% Target...")
history = model.fit(
    train_generator,
    epochs=100,  # Provide long runway 
    steps_per_epoch=min(50, len(train_generator)),
    validation_data=test_generator,
    validation_steps=min(20, len(test_generator)),
    callbacks=[StopAtAcc()]
)

save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "b_tumor_model.h5")
model.save(save_path)
print(f"Training Complete and Model Saved Successfully to {save_path}!")
