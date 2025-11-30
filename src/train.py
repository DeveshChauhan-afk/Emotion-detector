import os
from model import build_model
from utils import load_data
from tensorflow.keras.callbacks import ModelCheckpoint

train_dir = "dataset/train/"
val_dir = "dataset/validation/"
test_dir = "dataset/test/"

train_gen, val_gen, test_gen = load_data(train_dir, val_dir, test_dir)

model = build_model()
model.summary()

checkpoint = ModelCheckpoint(
    filepath="saved_models/emotion_model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

history = model.fit(
    train_gen,
    epochs=40,
    validation_data=val_gen,
    callbacks=[checkpoint]
)

print("Model training completed!")
