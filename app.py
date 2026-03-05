"""
=============================================================================
  Face Recognition Access Control — Web Application
  ---------------------------------------------------
  A Flask web app that uses MobileNetV2 face recognition to authenticate
  users via their webcam. Recognized faces get access to a secure dashboard;
  unrecognized faces are denied.

  Usage:
      python app.py
=============================================================================
"""

import os
import json
import base64
import io
import numpy as np
import cv2
from datetime import datetime

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import tensorflow as tf
from functools import wraps

# ─────────────────────────────────────────────────────────────────────────────
#  App Configuration
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "face_recognition_secure_key_2026"

# Model paths
MODEL_PATH = os.path.join("output", "face_recognition_model.keras")
CLASS_NAMES_PATH = os.path.join("output", "class_names.json")

# Recognition settings
CONFIDENCE_THRESHOLD = 0.60  # 60% minimum confidence to grant access
IMG_SIZE = (224, 224)

# ─────────────────────────────────────────────────────────────────────────────
#  Load Model & Class Names
# ─────────────────────────────────────────────────────────────────────────────

model = None
class_names = None

def load_model():
    global model, class_names
    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading model from: {MODEL_PATH}")
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[INFO] Model loaded successfully!")
    else:
        print(f"[WARNING] Model not found at: {MODEL_PATH}")
        print("[WARNING] Train a model first: python train_model.py --dataset dataset")

    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r") as f:
            class_names = json.load(f)
        print(f"[INFO] Classes loaded: {class_names}")
    else:
        print(f"[WARNING] Class names not found at: {CLASS_NAMES_PATH}")

# ─────────────────────────────────────────────────────────────────────────────
#  Face Detection & Recognition
# ─────────────────────────────────────────────────────────────────────────────

# Load Haar Cascade
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)


def decode_base64_image(data_url):
    """Decode a base64 data URL into an OpenCV image."""
    # Remove the data:image/...;base64, prefix
    if "," in data_url:
        data_url = data_url.split(",")[1]
    
    img_bytes = base64.b64decode(data_url)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img


def detect_and_recognize(image):
    """
    Detect faces in image and recognize them.
    Returns list of (label, confidence, bbox) tuples.
    """
    if model is None or class_names is None:
        return [], "Model not loaded"
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60)
    )
    
    if len(faces) == 0:
        return [], "No face detected"
    
    results = []
    for (x, y, w, h) in faces:
        # Crop face with padding
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        face_crop = image[y1:y2, x1:x2]
        face_resized = cv2.resize(face_crop, IMG_SIZE)
        
        # Preprocess for MobileNetV2
        face_array = np.expand_dims(face_resized, axis=0).astype(np.float32)
        face_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(face_array)
        
        # Predict
        predictions = model.predict(face_preprocessed, verbose=0)[0]
        max_idx = int(np.argmax(predictions))
        confidence = float(predictions[max_idx])
        
        if confidence >= CONFIDENCE_THRESHOLD:
            label = class_names[max_idx]
        else:
            label = "Unknown"
        
        results.append({
            "label": label,
            "confidence": round(confidence * 100, 2),
            "bbox": [int(x), int(y), int(w), int(h)]
        })
    
    return results, "OK"

# ─────────────────────────────────────────────────────────────────────────────
#  Auth Decorator
# ─────────────────────────────────────────────────────────────────────────────

def login_required(f):
    """Decorator to protect routes requiring face authentication."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("authenticated"):
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return decorated_function

# ─────────────────────────────────────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Face recognition login page."""
    return render_template("index.html")


@app.route("/scan", methods=["POST"])
def scan_face():
    """API endpoint to scan and recognize a face from webcam frame."""
    data = request.get_json()
    
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "No image data received"}), 400
    
    try:
        # Decode the base64 image from webcam
        image = decode_base64_image(data["image"])
        
        if image is None:
            return jsonify({"success": False, "error": "Failed to decode image"}), 400
        
        # Run face detection and recognition
        results, status = detect_and_recognize(image)
        
        if status != "OK":
            return jsonify({
                "success": False,
                "error": status,
                "faces": []
            })
        
        # Check if any recognized face is above threshold
        authenticated = False
        recognized_person = None
        
        for face in results:
            if face["label"] != "Unknown" and face["confidence"] >= CONFIDENCE_THRESHOLD * 100:
                authenticated = True
                recognized_person = face["label"]
                break
        
        if authenticated:
            session["authenticated"] = True
            session["user_name"] = recognized_person
            session["login_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            session["confidence"] = face["confidence"]
        
        return jsonify({
            "success": True,
            "authenticated": authenticated,
            "faces": results,
            "person": recognized_person
        })
        
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/dashboard")
@login_required
def dashboard():
    """Secure dashboard page — only accessible after face authentication."""
    return render_template(
        "dashboard.html",
        user_name=session.get("user_name", "Unknown"),
        login_time=session.get("login_time", ""),
        confidence=session.get("confidence", 0)
    )


@app.route("/logout")
def logout():
    """Clear session and redirect to login."""
    session.clear()
    return redirect(url_for("index"))


@app.route("/status")
def model_status():
    """Check if the model is loaded."""
    return jsonify({
        "model_loaded": model is not None,
        "classes": class_names or [],
        "threshold": CONFIDENCE_THRESHOLD * 100
    })


# ─────────────────────────────────────────────────────────────────────────────
#  Run Server
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_model()
    print("\n" + "=" * 60)
    print("  Face Recognition Access Control System")
    print("=" * 60)
    print("  Open in your browser: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, host="127.0.0.1", port=5000)
