"""
=============================================================================
  Face Recognition Model — Transfer Learning with MobileNetV2
  ------------------------------------------------------------
  This script builds, trains, and evaluates a face recognition model using
  MobileNetV2 as the base (pre-trained on ImageNet). It performs:

    1. Data loading & augmentation
    2. Model construction with MobileNetV2 backbone
    3. Two-phase training (frozen base → fine-tuning)
    4. Evaluation with classification report & confusion matrix
    5. Model saving

  Usage:
      python train_model.py --dataset dataset --epochs 30 --batch_size 32
=============================================================================
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# ─────────────────────────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────────────────────────

IMG_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
#  Data Loading & Augmentation
# ─────────────────────────────────────────────────────────────────────────────


def create_data_generators(dataset_dir: str, batch_size: int, val_split: float = 0.2):
    """
    Create training and validation data generators with augmentation.

    The dataset directory should have the structure:
        dataset/
        ├── Person_A/
        │   ├── img001.jpg
        │   ├── img002.jpg
        │   └── ...
        ├── Person_B/
        │   ├── img001.jpg
        │   └── ...
        └── ...

    Args:
        dataset_dir: Path to the root dataset directory.
        batch_size:  Batch size for training.
        val_split:   Fraction of data to use for validation.

    Returns:
        train_gen, val_gen, num_classes, class_names
    """
    # Training data augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
        validation_split=val_split,
    )

    # Validation data — only preprocessing, no augmentation
    val_datagen = ImageDataGenerator(
        preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
        validation_split=val_split,
    )

    print(f"\n[INFO] Loading dataset from: {os.path.abspath(dataset_dir)}")

    train_gen = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=SEED,
    )

    val_gen = val_datagen.flow_from_directory(
        dataset_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=SEED,
    )

    num_classes = train_gen.num_classes
    class_names = list(train_gen.class_indices.keys())

    print(f"[INFO] Found {train_gen.samples} training images")
    print(f"[INFO] Found {val_gen.samples} validation images")
    print(f"[INFO] Number of classes: {num_classes}")
    print(f"[INFO] Classes: {class_names}\n")

    return train_gen, val_gen, num_classes, class_names


# ─────────────────────────────────────────────────────────────────────────────
#  Model Construction
# ─────────────────────────────────────────────────────────────────────────────


def build_model(num_classes: int) -> Model:
    """
    Build a face recognition model using MobileNetV2 as the backbone.

    Architecture:
        MobileNetV2 (frozen) → GlobalAveragePooling2D → Dense(256) →
        BatchNorm → Dropout(0.5) → Dense(128) → BatchNorm →
        Dropout(0.3) → Dense(num_classes, softmax)

    Args:
        num_classes: Number of people/classes to recognize.

    Returns:
        Compiled Keras Model.
    """
    # Load MobileNetV2 pre-trained on ImageNet (without top classification layers)
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=INPUT_SHAPE,
    )

    # Freeze base model layers initially
    base_model.trainable = False

    # Build classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = Dense(256, activation="relu", name="fc1")(x)
    x = BatchNormalization(name="bn1")(x)
    x = Dropout(0.5, name="dropout1")(x)
    x = Dense(128, activation="relu", name="fc2")(x)
    x = BatchNormalization(name="bn2")(x)
    x = Dropout(0.3, name="dropout2")(x)
    output = Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=base_model.input, outputs=output, name="FaceRecognition_MobileNetV2")

    print("\n" + "=" * 60)
    print("  Model Architecture Summary")
    print("=" * 60)
    model.summary(line_length=80)

    return model, base_model


# ─────────────────────────────────────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────────────────────────────────────


def train_model(
    model: Model,
    base_model,
    train_gen,
    val_gen,
    epochs: int = 30,
    fine_tune_epochs: int = 20,
    fine_tune_at: int = 100,
    output_dir: str = "output",
):
    """
    Two-phase training strategy:
        Phase 1: Train only the classification head (base frozen).
        Phase 2: Fine-tune the top layers of MobileNetV2.

    Args:
        model:            The compiled Keras model.
        base_model:       The MobileNetV2 base model reference.
        train_gen:        Training data generator.
        val_gen:          Validation data generator.
        epochs:           Epochs for Phase 1.
        fine_tune_epochs: Additional epochs for Phase 2.
        fine_tune_at:     Layer index from which to unfreeze.
        output_dir:       Directory to save outputs.

    Returns:
        history1, history2 — training histories for both phases.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Callbacks ──
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ),
        ModelCheckpoint(
            os.path.join(output_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  PHASE 1: Train Classification Head (Base Frozen)                    ║
    # ╚═══════════════════════════════════════════════════════════════════════╝

    print("\n" + "=" * 60)
    print("  PHASE 1: Training Classification Head")
    print(f"  Base model layers frozen: {len(base_model.layers)}")
    print(f"  Epochs: {epochs}")
    print("=" * 60 + "\n")

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history1 = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # ╔═══════════════════════════════════════════════════════════════════════╗
    # ║  PHASE 2: Fine-Tune Top Layers of MobileNetV2                       ║
    # ╚═══════════════════════════════════════════════════════════════════════╝

    print("\n" + "=" * 60)
    print("  PHASE 2: Fine-Tuning MobileNetV2")
    print(f"  Unfreezing layers from index {fine_tune_at} onwards")
    print(f"  Additional epochs: {fine_tune_epochs}")
    print("=" * 60 + "\n")

    # Unfreeze top layers of base model
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    trainable_count = sum(1 for layer in model.layers if layer.trainable)
    non_trainable_count = sum(1 for layer in model.layers if not layer.trainable)
    print(f"[INFO] Trainable layers: {trainable_count}")
    print(f"[INFO] Non-trainable layers: {non_trainable_count}\n")

    # Re-compile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Update checkpoint for fine-tuning
    callbacks_ft = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-8,
            verbose=1,
        ),
        ModelCheckpoint(
            os.path.join(output_dir, "best_model_finetuned.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    total_epochs = epochs + fine_tune_epochs

    history2 = model.fit(
        train_gen,
        epochs=total_epochs,
        initial_epoch=history1.epoch[-1] + 1,
        validation_data=val_gen,
        callbacks=callbacks_ft,
        verbose=1,
    )

    return history1, history2


# ─────────────────────────────────────────────────────────────────────────────
#  Visualization
# ─────────────────────────────────────────────────────────────────────────────


def plot_training_history(history1, history2, output_dir: str = "output"):
    """Plot training & validation accuracy/loss curves for both phases."""

    # Combine histories
    acc = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    epochs_range = range(1, len(acc) + 1)
    phase1_end = len(history1.history["accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Face Recognition — MobileNetV2 Transfer Learning", fontsize=16, fontweight="bold")

    # ── Accuracy Plot ──
    axes[0].plot(epochs_range, acc, "b-", linewidth=2, label="Training Accuracy")
    axes[0].plot(epochs_range, val_acc, "r-", linewidth=2, label="Validation Accuracy")
    axes[0].axvline(x=phase1_end, color="gray", linestyle="--", alpha=0.7, label="Fine-tuning Start")
    axes[0].set_title("Model Accuracy", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])

    # ── Loss Plot ──
    axes[1].plot(epochs_range, loss, "b-", linewidth=2, label="Training Loss")
    axes[1].plot(epochs_range, val_loss, "r-", linewidth=2, label="Validation Loss")
    axes[1].axvline(x=phase1_end, color="gray", linestyle="--", alpha=0.7, label="Fine-tuning Start")
    axes[1].set_title("Model Loss", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "training_history.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Training history plot saved to: {plot_path}")


def plot_confusion_matrix(model, val_gen, class_names, output_dir: str = "output"):
    """Generate and plot confusion matrix on validation data."""

    print("\n[INFO] Generating confusion matrix...")

    # Get predictions
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_gen.classes

    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n" + "=" * 60)
    print("  Classification Report")
    print("=" * 60)
    print(report)

    # Save report
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"[INFO] Classification report saved to: {report_path}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(8, len(class_names) * 1.2), max(6, len(class_names))))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
    )
    plt.title("Confusion Matrix — Face Recognition", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[INFO] Confusion matrix saved to: {cm_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Train a face recognition model using MobileNetV2 Transfer Learning"
    )
    parser.add_argument(
        "--dataset", type=str, default="dataset",
        help="Path to dataset directory (default: 'dataset')"
    )
    parser.add_argument(
        "--epochs", type=int, default=20,
        help="Number of epochs for Phase 1 — head training (default: 20)"
    )
    parser.add_argument(
        "--fine_tune_epochs", type=int, default=15,
        help="Number of additional epochs for Phase 2 — fine-tuning (default: 15)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--output", type=str, default="output",
        help="Output directory for model and plots (default: 'output')"
    )
    parser.add_argument(
        "--fine_tune_at", type=int, default=100,
        help="Layer index to start unfreezing from (default: 100)"
    )

    args = parser.parse_args()

    # ── Validate dataset ──
    if not os.path.isdir(args.dataset):
        print(f"\n[ERROR] Dataset directory not found: {args.dataset}")
        print("Please collect face images first using collect_faces.py:")
        print("  python collect_faces.py --name 'Person Name' --count 100")
        return

    subdirs = [d for d in os.listdir(args.dataset) if os.path.isdir(os.path.join(args.dataset, d))]
    if len(subdirs) < 2:
        print(f"\n[ERROR] Need at least 2 classes (people) in the dataset.")
        print(f"Found {len(subdirs)} class(es): {subdirs}")
        print("Collect more faces using: python collect_faces.py --name 'Another Person' --count 100")
        return

    # ── Load Data ──
    train_gen, val_gen, num_classes, class_names = create_data_generators(
        args.dataset, args.batch_size
    )

    # ── Build Model ──
    model, base_model = build_model(num_classes)

    # ── Train Model ──
    history1, history2 = train_model(
        model,
        base_model,
        train_gen,
        val_gen,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        fine_tune_at=args.fine_tune_at,
        output_dir=args.output,
    )

    # ── Save Final Model ──
    final_model_path = os.path.join(args.output, "face_recognition_model.keras")
    model.save(final_model_path)
    print(f"\n[INFO] Final model saved to: {final_model_path}")

    # ── Save class names ──
    class_map_path = os.path.join(args.output, "class_names.json")
    with open(class_map_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"[INFO] Class mapping saved to: {class_map_path}")

    # ── Visualize Results ──
    plot_training_history(history1, history2, args.output)
    plot_confusion_matrix(model, val_gen, class_names, args.output)

    print("\n" + "=" * 60)
    print("  [DONE] Training Complete!")
    print("=" * 60)
    print(f"  Model saved to:     {final_model_path}")
    print(f"  Class names:        {class_map_path}")
    print(f"  Training plots:     {os.path.join(args.output, 'training_history.png')}")
    print(f"  Confusion matrix:   {os.path.join(args.output, 'confusion_matrix.png')}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
