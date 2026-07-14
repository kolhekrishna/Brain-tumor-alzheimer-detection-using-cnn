import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input, EfficientNetB0
from tensorflow.keras import layers, models
import os

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alzhemer", "AugmentedAlzheimerDataset")

datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    zoom_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    data_dir, target_size=(224, 224), batch_size=32, class_mode='categorical', subset='training'
)
val_generator = datagen.flow_from_directory(
    data_dir, target_size=(224, 224), batch_size=32, class_mode='categorical', subset='validation'
)

# Load pretrained model and unfreeze top 40 layers for fine-tuning
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(4, activation='softmax')
])

# Use lower learning rate to safely fine-tune weights
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

class StopAtAcc(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs={}):
        val_acc = logs.get('val_accuracy')
        if val_acc is not None and val_acc >= 0.90:
            print(f"\nReached {val_acc*100:.2f}% validation accuracy. Target met!")
            self.model.stop_training = True

print("Fine-tuning Alzheimer Model for 90% Target...")
history = model.fit(
    train_generator,
    epochs=100,
    steps_per_epoch=min(50, len(train_generator)),
    validation_data=val_generator,
    validation_steps=min(20, len(val_generator)),
    callbacks=[StopAtAcc()]
)

save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alzheimer_model.h5")
model.save(save_path)
print(f"Training Complete and Model Saved Successfully to {save_path}!")
