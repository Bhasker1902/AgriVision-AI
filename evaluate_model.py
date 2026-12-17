
import tensorflow as tf
import numpy as np
import json
import pandas as pd

from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 224
BATCH_SIZE = 32

# Load class names
with open("class_names.json", "r") as file:
    class_names = json.load(file)

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "processed_dataset/test",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Verify class order
if test_ds.class_names != class_names:
    raise ValueError("Class names do not match!")

# Load trained model
model = tf.keras.models.load_model("agrivision_model.keras")

# Evaluate model
loss, accuracy = model.evaluate(test_ds)

print("\nTEST RESULTS")
print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("Test Loss:", round(loss, 4))

# Actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

# Predictions
predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print("\nCLASSIFICATION REPORT\n")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print(report)

# Save confusion matrix
cm = confusion_matrix(y_true, y_pred)

pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names
).to_csv("confusion_matrix.csv")

print("Confusion matrix saved successfully!")
