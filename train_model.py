import tensorflow as tf
from tensorflow.keras import layers, models
import json
import os

# =========================
# SETTINGS
# =========================

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 5

# =========================
# LOAD DATASET
# =========================

print("Loading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("Loading validation dataset...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# =========================
# CLASS NAMES
# =========================

class_names = train_ds.class_names
num_classes = len(class_names)

print("\nNumber of classes:", num_classes)
print("Classes:")

for i, name in enumerate(class_names):
    print(i, ":", name)

# Save class names
os.makedirs("model", exist_ok=True)

with open("model/class_names.json", "w") as f:
    json.dump(class_names, f)

# =========================
# PERFORMANCE
# =========================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# =========================
# CNN MODEL
# =========================

model = models.Sequential([
    
    layers.Input(shape=(128, 128, 3)),

    # Data normalization
    layers.Rescaling(1./255),

    # First block
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    # Second block
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    # Third block
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    # Classification
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(num_classes, activation="softmax")
])

# =========================
# COMPILE
# =========================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =========================
# MODEL SUMMARY
# =========================

print("\nModel Summary:")
model.summary()

# =========================
# TRAIN MODEL
# =========================

print("\nStarting training...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# =========================
# SAVE MODEL
# =========================

model.save("model/plant_disease_model.keras")

print("\n================================")
print("MODEL TRAINING COMPLETED!")
print("================================")

print("\nModel saved at:")
print("model/plant_disease_model.keras")

print("\nClass names saved at:")
print("model/class_names.json")