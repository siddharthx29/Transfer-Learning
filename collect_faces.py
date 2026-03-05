"""
=============================================================================
  Face Data Collection Script
  ---------------------------
  This script captures face images from your webcam using OpenCV's Haar
  Cascade face detector. It saves cropped face images into a person-specific
  folder inside the 'dataset/' directory.

  Usage:
      python collect_faces.py --name "Person Name" --count 100
=============================================================================
"""

import cv2
import os
import argparse
import time


def collect_faces(person_name: str, num_images: int = 100, output_dir: str = "dataset"):
    """
    Capture face images from webcam and save them to dataset/<person_name>/.

    Args:
        person_name: Name/label for the person (used as folder name).
        num_images:  Number of face images to capture.
        output_dir:  Root directory for storing dataset images.
    """
    # Create output directory
    save_path = os.path.join(output_dir, person_name)
    os.makedirs(save_path, exist_ok=True)

    # Load Haar Cascade for face detection
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Please check your camera.")
        return

    print(f"\n{'='*60}")
    print(f"  Collecting faces for: {person_name}")
    print(f"  Target images: {num_images}")
    print(f"  Save location: {os.path.abspath(save_path)}")
    print(f"{'='*60}")
    print("\n  Press 'q' to quit early.\n")

    count = 0
    frame_count = 0

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Failed to grab frame. Retrying...")
            continue

        frame_count += 1

        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            # Add padding around the detected face
            padding = 20
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(frame.shape[1], x + w + padding)
            y2 = min(frame.shape[0], y + h + padding)

            # Crop and resize the face
            face_img = frame[y1:y2, x1:x2]
            face_img = cv2.resize(face_img, (224, 224))

            # Save every 3rd frame to get variety
            if frame_count % 3 == 0:
                filename = os.path.join(save_path, f"{person_name}_{count:04d}.jpg")
                cv2.imwrite(filename, face_img)
                count += 1

            # Draw rectangle and info on display frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Captured: {count}/{num_images}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if count >= num_images:
                break

        # Show the frame
        cv2.imshow(f"Collecting Faces - {person_name}", frame)

        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n[INFO] Collection stopped by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\n[SUCCESS] Collected {count} face images for '{person_name}'")
    print(f"[INFO] Images saved to: {os.path.abspath(save_path)}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Collect face images from webcam for training."
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Name of the person (used as label/folder name)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="Number of face images to capture (default: 100)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="dataset",
        help="Output directory for the dataset (default: 'dataset')",
    )

    args = parser.parse_args()
    collect_faces(args.name, args.count, args.output)


if __name__ == "__main__": 
    main()
