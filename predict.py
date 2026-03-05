"""
=============================================================================
  Real-Time Face Recognition — Inference Script
  -----------------------------------------------
  This script loads the trained MobileNetV2 face recognition model and
  performs real-time face identification using your webcam.

  Usage:
      python predict.py --model output/face_recognition_model.keras
=============================================================================
"""

import os
import json
import argparse
import cv2
import numpy as np
import tensorflow as tf


def load_model_and_classes(model_path: str, class_names_path: str = None):
    """Load the trained model and class name mapping."""

    print(f"[INFO] Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)

    # Try to find class_names.json
    if class_names_path is None:
        class_names_path = os.path.join(os.path.dirname(model_path), "class_names.json")

    if os.path.exists(class_names_path):
        with open(class_names_path, "r") as f:
            class_names = json.load(f)
        print(f"[INFO] Loaded {len(class_names)} classes: {class_names}")
    else:
        print(f"[WARNING] Class names file not found: {class_names_path}")
        class_names = None

    return model, class_names


def preprocess_face(face_img: np.ndarray) -> np.ndarray:
    """Preprocess a cropped face image for MobileNetV2 prediction."""
    face_resized = cv2.resize(face_img, (224, 224))
    face_array = np.expand_dims(face_resized, axis=0).astype(np.float32)
    face_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(face_array)
    return face_preprocessed


def predict_face(model, face_img: np.ndarray, class_names: list, threshold: float = 0.6):
    """
    Predict the identity of a face.

    Args:
        model:       Trained Keras model.
        face_img:    Cropped BGR face image.
        class_names: List of class labels.
        threshold:   Minimum confidence to accept a prediction.

    Returns:
        (label, confidence) if confidence >= threshold, else ("Unknown", confidence).
    """
    preprocessed = preprocess_face(face_img)
    predictions = model.predict(preprocessed, verbose=0)[0]
    max_idx = np.argmax(predictions)
    confidence = predictions[max_idx]

    if confidence >= threshold and class_names is not None:
        label = class_names[max_idx]
    else:
        label = "Unknown"

    return label, float(confidence)


def run_realtime_recognition(model_path: str, threshold: float = 0.6):
    """Run real-time face recognition using webcam."""

    model, class_names = load_model_and_classes(model_path)

    # Load face detector
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    print(f"\n{'='*60}")
    print("  Real-Time Face Recognition")
    print(f"  Confidence threshold: {threshold}")
    print(f"  Press 'q' to quit")
    print(f"{'='*60}\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5, minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            # Add padding
            padding = 20
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1], x + w + padding)
            y2 = min(frame.shape[0], y + h + padding)

            face_crop = frame[y1:y2, x1:x2]

            # Predict
            label, confidence = predict_face(model, face_crop, class_names, threshold)

            # Color based on recognition
            if label == "Unknown":
                color = (0, 0, 255)  # Red for unknown
            else:
                color = (0, 255, 0)  # Green for recognized

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Draw label background
            text = f"{label} ({confidence:.1%})"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(
                frame,
                (x, y - text_size[1] - 10),
                (x + text_size[0] + 10, y),
                color,
                -1,
            )
            cv2.putText(
                frame,
                text,
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        # Show FPS info
        cv2.putText(
            frame, "Press 'q' to quit",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
        )

        cv2.imshow("Face Recognition — MobileNetV2", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Recognition session ended.")


def predict_single_image(model_path: str, image_path: str, threshold: float = 0.6):
    """Predict face in a single image file."""

    model, class_names = load_model_and_classes(model_path)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    image = cv2.imread(image_path)
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60))

    print(f"\n[INFO] Detected {len(faces)} face(s) in: {image_path}")

    for i, (x, y, w, h) in enumerate(faces):
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        face_crop = image[y1:y2, x1:x2]

        label, confidence = predict_face(model, face_crop, class_names, threshold)
        print(f"  Face {i+1}: {label} (confidence: {confidence:.2%})")

        color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            image,
            f"{label} ({confidence:.1%})",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    # Save result
    result_path = os.path.splitext(image_path)[0] + "_result.jpg"
    cv2.imwrite(result_path, image)
    print(f"[INFO] Result saved to: {result_path}")

    cv2.imshow("Face Recognition Result", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Face Recognition — Inference")
    parser.add_argument(
        "--model", type=str, default="output/face_recognition_model.keras",
        help="Path to trained model file"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="Path to a single image for prediction (omit for webcam mode)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.6,
        help="Confidence threshold for recognition (default: 0.6)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"\n[ERROR] Model file not found: {args.model}")
        print("Train a model first using: python train_model.py --dataset dataset")
        return

    if args.image:
        predict_single_image(args.model, args.image, args.threshold)
    else:
        run_realtime_recognition(args.model, args.threshold)


if __name__ == "__main__":
    main()
