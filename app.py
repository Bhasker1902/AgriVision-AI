
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from io import BytesIO

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# Load trained AI model
model = tf.keras.models.load_model("agrivision_model.keras")

# Load class names
with open("class_names.json", "r") as file:
    class_names = json.load(file)

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Predict crop disease
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "Please upload an image."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    try:
        image = Image.open(BytesIO(file.read())).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image)
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)

        predicted_index = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100

        disease = class_names[predicted_index]

        return jsonify({
            "success": True,
            "prediction": disease.replace("_", " "),
            "confidence": round(confidence, 2)
        })

    except Exception:
        return jsonify({
            "success": False,
            "error": "Unable to process this image. Please upload a valid image."
        }), 400

# Handle large files
@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "Image is too large. Maximum size is 5 MB."
    }), 413

if __name__ == "__main__":
    app.run(debug=True)
