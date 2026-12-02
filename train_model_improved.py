import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import json
import os
import matplotlib.pyplot as plt


# ==========================================
# SETTINGS
# ==========================================

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 8

MODEL_PATH = "model/plant_disease_model_mobilenet.keras"


# ==========================================
# LOAD DATASET
# ==========================================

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


# ==========================================
# CLASS INFORMATION
# ==========================================

class_names = train_ds.class_names
num_classes = len(class_names)

print("\n================================")
print("DATASET INFORMATION")
print("================================")

print("Number of classes:", num_classes)

for i, name in enumerate(class_names):
    print(i, ":", name)


# Save class names

os.makedirs("model", exist_ok=True)

with open("model/class_names_mobilenet.json", "w") as f:
    json.dump(class_names, f)


# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.1)
])


# ==========================================
# PERFORMANCE
# ==========================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)


# ==========================================
# MOBILE NET V2 BASE MODEL
# ==========================================

print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers

base_model.trainable = False


# ==========================================
# BUILD MODEL
# ==========================================

inputs = layers.Input(
    shape=(224, 224, 3)
)

x = data_augmentation(inputs)

x = preprocess_input(x)
x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    256,
    activation="relu"
)(x)

x = layers.Dropout(0.4)(x)

outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs,
    outputs
)


# ==========================================
# COMPILE
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# MODEL SUMMARY
# ==========================================

print("\n================================")
print("MODEL SUMMARY")
print("================================")

model.summary()


# ==========================================
# CALLBACKS
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    min_lr=0.000001,
    verbose=1
)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\n================================")
print("STARTING MODEL TRAINING")
print("================================\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        reduce_lr
    ]
)


# ==========================================
# SAVE MODEL
# ==========================================

model.save(MODEL_PATH)

print("\n================================")
print("IMPROVED MODEL TRAINING COMPLETED")
print("================================")

print("\nModel saved at:")
print(MODEL_PATH)


# ==========================================
# BEST ACCURACY
# ==========================================

best_val_accuracy = max(
    history.history["val_accuracy"]
)

best_train_accuracy = max(
    history.history["accuracy"]
)

print("\nBest Training Accuracy:",
      round(best_train_accuracy * 100, 2), "%")

print("Best Validation Accuracy:",
      round(best_val_accuracy * 100, 2), "%")


# ==========================================
# CREATE RESULTS FOLDER
# ==========================================

os.makedirs("results", exist_ok=True)


# ==========================================
# ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(8, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "Training and Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.grid()

plt.savefig(
    "results/accuracy_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "Training and Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.grid()

plt.savefig(
    "results/loss_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\nGraphs saved in:")
print("results/accuracy_graph.png")
print("results/loss_graph.png")