"""
=============================================================================
  Generate Sample Dataset for Testing
  -------------------------------------
  This script creates a small synthetic face dataset for quick testing
  of the training pipeline. Uses OpenCV's Haar Cascade to detect faces
  from generated/synthetic images.

  For real use: replace with collect_faces.py to capture actual faces.

  Usage:
      python generate_sample_dataset.py
=============================================================================
"""

import os
import cv2
import numpy as np


def generate_synthetic_face(person_id: int, img_index: int, img_size: int = 224):
    """
    Generate a synthetic face-like image for testing purposes.
    Each 'person' gets a unique color scheme and pattern.
    """
    np.random.seed(person_id * 1000 + img_index)

    # Base color unique to each person
    hue = (person_id * 47) % 180
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8)

    # Background gradient
    for y in range(img_size):
        for x in range(img_size):
            img[y, x] = [hue, 80 + int(100 * y / img_size), 150 + int(80 * x / img_size)]

    img = cv2.cvtColor(img, cv2.COLOR_HSV2BGR)

    # Add face-like ellipse
    center = (img_size // 2, img_size // 2)
    face_color = (
        int(180 + person_id * 15) % 256,
        int(160 + person_id * 20) % 256,
        int(140 + person_id * 25) % 256,
    )
    cv2.ellipse(img, center, (60, 75), 0, 0, 360, face_color, -1)

    # Eyes
    eye_y = img_size // 2 - 15
    left_eye = (img_size // 2 - 25, eye_y)
    right_eye = (img_size // 2 + 25, eye_y)
    cv2.circle(img, left_eye, 8, (50, 50, 50), -1)
    cv2.circle(img, right_eye, 8, (50, 50, 50), -1)
    cv2.circle(img, left_eye, 3, (200, 200, 200), -1)
    cv2.circle(img, right_eye, 3, (200, 200, 200), -1)

    # Nose
    nose_center = (img_size // 2, img_size // 2 + 5)
    cv2.circle(img, nose_center, 5, (face_color[0] - 20, face_color[1] - 20, face_color[2] - 20), -1)

    # Mouth
    mouth_center = (img_size // 2, img_size // 2 + 25)
    cv2.ellipse(img, mouth_center, (20, 8), 0, 0, 180, (80, 80, 80 + person_id * 10 % 50), -1)

    # Add some unique features per person
    if person_id % 3 == 0:  # Glasses
        cv2.circle(img, left_eye, 14, (50, 50, 50), 2)
        cv2.circle(img, right_eye, 14, (50, 50, 50), 2)
        cv2.line(img, (left_eye[0] + 14, eye_y), (right_eye[0] - 14, eye_y), (50, 50, 50), 2)

    if person_id % 2 == 0:  # Hair
        cv2.ellipse(img, (img_size // 2, img_size // 2 - 55), (65, 30), 0, 180, 360,
                     (30 + person_id * 10 % 50, 20, 10), -1)

    # Add random noise/variation for each image
    noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Random brightness shift
    brightness = np.random.randint(-20, 20)
    img = np.clip(img.astype(np.int16) + brightness, 0, 255).astype(np.uint8)

    # Random slight rotation
    angle = np.random.uniform(-10, 10)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    img = cv2.warpAffine(img, M, (img_size, img_size))

    return img


def generate_sample_dataset(output_dir: str = "dataset", num_people: int = 5, images_per_person: int = 50):
    """Generate a synthetic dataset for testing the training pipeline."""

    people_names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace"]

    print(f"\n{'='*60}")
    print("  Generating Sample Face Dataset")
    print(f"{'='*60}")
    print(f"  People: {num_people}")
    print(f"  Images per person: {images_per_person}")
    print(f"  Total images: {num_people * images_per_person}")
    print(f"  Output: {os.path.abspath(output_dir)}")
    print(f"{'='*60}\n")

    for person_id in range(num_people):
        person_name = people_names[person_id % len(people_names)]
        person_dir = os.path.join(output_dir, person_name)
        os.makedirs(person_dir, exist_ok=True)

        for img_idx in range(images_per_person):
            img = generate_synthetic_face(person_id, img_idx)
            filename = os.path.join(person_dir, f"{person_name}_{img_idx:04d}.jpg")
            cv2.imwrite(filename, img)

        print(f"  [OK] Generated {images_per_person} images for '{person_name}'")

    print(f"\n[SUCCESS] Dataset generated at: {os.path.abspath(output_dir)}")
    print(f"[INFO] You can now train with: python train_model.py --dataset {output_dir}\n")


if __name__ == "__main__":
    generate_sample_dataset()
