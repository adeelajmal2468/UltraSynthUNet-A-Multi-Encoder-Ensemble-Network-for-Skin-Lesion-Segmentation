"""Train the ISIC2018 DenseNet201 + U-Net; rerun to resume the last complete epoch.
TensorFlow 2.10. H5 full-model checkpoints retain the optimizer.
Never start two training processes in the same output directory.
"""
import csv
import shutil
import gc
import hashlib
import json
import os
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots even when running without a GUI.
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from ISIC2018_UNET_plus_DenseNet201 import unet_model, binary_iou, dice_coefficient

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 6
MASK_THRESHOLD = 128
EPOCHS = 100  # Total target, NOT additional epochs after resume.
KEEP_RECENT_CHECKPOINTS = 2
TRAIN_STEPS_DIVISOR = 6  # Intentionally use one-sixth of available training batches.

RESULTS_DIR = Path(r"E:\ISIC2018_seg\Weights_DenseNet201_UNET")
FINAL_MODEL = RESULTS_DIR / "ISIC2018_DenseNet201_UNET.h5"
BEST_MODEL = RESULTS_DIR / "ISIC2018_DenseNet201_UNET_best.h5"
BEST_STATE = RESULTS_DIR / "ISIC2018_DenseNet201_UNET_best_state.json"
HISTORY_CSV = RESULTS_DIR / "ISIC2018_DenseNet201_UNET_training_log.csv"
HISTORY_PKL = RESULTS_DIR / "ISIC2018_DenseNet201_UNET_training_history.pkl"

RUN_CONFIG = RESULTS_DIR / "ISIC2018_DenseNet201_UNET_run_config.json"
CHECKPOINT_PATTERN = re.compile(r"^ISIC2018_DenseNet201_UNET_epoch_(\d+)\.h5$")
CUSTOM_OBJECTS = {
    "binary_iou": binary_iou,
    "dice_coefficient": dice_coefficient,
}


# --------------------------------------------------
# FILE HELPERS
# --------------------------------------------------

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_save_model(model, path):
    """Save the whole model and optimizer, then publish atomically."""
    temp_path = path.with_name(path.stem + ".saving.h5")
    try:
        model.save(str(temp_path), include_optimizer=True)
        os.replace(str(temp_path), str(path))
    finally:
        if temp_path.exists():
            temp_path.unlink()


def atomic_write_json(path, payload):
    temp_path = path.with_suffix(".tmp.json")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(str(temp_path), str(path))
    finally:
        if temp_path.exists():
            temp_path.unlink()


def checkpoint_files():
    pairs = []
    for path in RESULTS_DIR.glob("ISIC2018_DenseNet201_UNET_epoch_*.h5"):
        match = CHECKPOINT_PATTERN.fullmatch(path.name)
        if match:
            pairs.append((int(match.group(1)), path))
    return sorted(pairs, key=lambda pair: pair[0], reverse=True)


def load_resume_checkpoint(batches_per_epoch):
    candidates = checkpoint_files()
    if not candidates:
        return None, 0

    for completed_epochs, path in candidates:
        model = None
        try:
            print("Trying checkpoint:", path)
            model = tf.keras.models.load_model(
                str(path),
                custom_objects=CUSTOM_OBJECTS,
                compile=True,
            )
            if model.name != "DenseNet201_Binary_UNet":
                raise ValueError("Checkpoint model name differs.")
            if not isinstance(model.optimizer, tf.keras.optimizers.Adamax):
                raise RuntimeError("Adamax optimizer was not restored.")
            expected_steps = completed_epochs * batches_per_epoch
            if int(model.optimizer.iterations.numpy()) != expected_steps:
                raise RuntimeError(
                    f"Optimizer iteration count differs from configured training steps: "
                    f"expected {expected_steps}, restored {int(model.optimizer.iterations.numpy())}."
                )
            if len(model.optimizer.variables()) < 2 * len(model.trainable_weights) + 1:
                raise RuntimeError("Adamax optimizer slots appear missing.")
            # The archived DenseNet201 encoder is a flat graph, unlike
            # DenseNet121's nested feature extractor. Check its weighted
            # layers directly instead of looking for a nested encoder.
            unexpected = [layer.name for layer in model.layers
                          if layer.trainable_weights
                          and not layer.name.startswith("decoder")
                          and layer.name != "binary_segmentation_mask"]
            if unexpected:
                raise ValueError(f"Checkpoint encoder must be frozen; unexpected trainable layers: {unexpected}")
            if model.input_shape[1:] != (224, 224, 3):
                raise ValueError("Checkpoint input shape differs.")
            if model.output_shape[1:] != (224, 224, 1):
                raise ValueError("Checkpoint is not a binary U-Net.")
            print("Resuming after completed epoch:", completed_epochs)
            print("Restored optimizer iterations:", int(model.optimizer.iterations.numpy()))
            return model, completed_epochs
        except Exception as exc:
            print("Checkpoint unusable:", path.name, "-", exc)
            del model
            tf.keras.backend.clear_session()
            gc.collect()

    raise RuntimeError(
        "Checkpoints exist, but none could be loaded. No new training "
        "was started. Inspect the errors above."
    )


def read_csv_rows():
    if not HISTORY_CSV.exists() or HISTORY_CSV.stat().st_size == 0:
        return [], []
    with open(HISTORY_CSV, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = []
        for row in reader:
            try:
                epoch = int(row["epoch"])
                if row.get("val_loss") in (None, ""):
                    continue
                float(row["val_loss"])
                rows.append((epoch, row))
            except (ValueError, TypeError, KeyError):
                print("Skipping incomplete CSV history row.")
    return fields, rows


def reconcile_csv(completed_epochs):
    """Discard log rows from epochs without a completed checkpoint."""
    fields, rows = read_csv_rows()
    kept = [(epoch, row) for epoch, row in rows if epoch < completed_epochs]
    if not fields:
        return

    # Overwrite to remove duplicate/uncommitted epoch records after a crash.
    temp_path = HISTORY_CSV.with_suffix(".tmp.csv")
    try:
        with open(temp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            seen = set()
            for epoch, row in kept:
                if epoch in seen:
                    continue
                writer.writerow(row)
                seen.add(epoch)
        os.replace(str(temp_path), str(HISTORY_CSV))
    finally:
        if temp_path.exists():
            temp_path.unlink()


def get_val_loss_for_epoch(completed_epochs):
    _, rows = read_csv_rows()
    target = completed_epochs - 1  # CSVLogger uses zero-based epoch IDs.
    for epoch, row in reversed(rows):
        if epoch == target:
            return float(row["val_loss"])
    return None


def read_best_loss():
    if not BEST_MODEL.exists() or not BEST_STATE.exists():
        return float("inf")
    try:
        with open(BEST_STATE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("model_sha256") != sha256(BEST_MODEL):
            return float("inf")
        return float(saved["val_loss"])
    except (ValueError, TypeError, OSError, KeyError):
        return float("inf")


# --------------------------------------------------
# EPOCH-LEVEL FULL-MODEL CHECKPOINTS
# --------------------------------------------------

class SaveResumeAndBest(tf.keras.callbacks.Callback):
    def __init__(self, train_steps, best_val_loss=float("inf")):
        super().__init__()
        self.best_val_loss = best_val_loss
        self.train_steps = train_steps

    def save_best_if_better(self, val_loss, completed_epochs):
        if val_loss is None or not np.isfinite(val_loss):
            return
        if val_loss < self.best_val_loss or not BEST_MODEL.exists():
            # Copy the committed full-model checkpoint; avoid serializing twice.
            source = RESULTS_DIR / f"ISIC2018_DenseNet201_UNET_epoch_{completed_epochs:04d}.h5"
            temporary = BEST_MODEL.with_name(BEST_MODEL.stem + ".saving.h5")
            try:
                shutil.copyfile(source, temporary)
                os.replace(temporary, BEST_MODEL)
            finally:
                if temporary.exists():
                    temporary.unlink()
            atomic_write_json(
                BEST_STATE,
                {"epoch": completed_epochs, "val_loss": float(val_loss),
                 "model_sha256": sha256(BEST_MODEL)},
            )
            self.best_val_loss = float(val_loss)
            print("Saved new best model (val_loss={:.6f}).".format(val_loss))

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if "val_loss" not in logs or any(not np.isfinite(float(v)) for v in logs.values()):
            raise RuntimeError("Nonfinite epoch metric; checkpoint not committed.")
        completed_epochs = epoch + 1
        expected_steps = completed_epochs * self.train_steps
        if int(self.model.optimizer.iterations.numpy()) != expected_steps:
            raise RuntimeError("Unexpected optimizer iterations; configured epoch not committed.")
        path = RESULTS_DIR / "ISIC2018_DenseNet201_UNET_epoch_{:04d}.h5".format(
            completed_epochs
        )

        # A valid complete checkpoint is the authority for resuming.
        atomic_save_model(self.model, path)
        print("Saved resume checkpoint:", path.name)

        self.save_best_if_better(logs.get("val_loss"), completed_epochs)

        # Keep just the two newest full checkpoints + the best model.
        for _, old_path in checkpoint_files()[KEEP_RECENT_CHECKPOINTS:]:
            old_path.unlink()


# --------------------------------------------------
# HISTORY EXPORT AND PLOTS
# --------------------------------------------------

def export_history_and_plots():
    _, rows = read_csv_rows()
    if not rows:
        print("No completed history rows to plot yet.")
        return

    history = {}
    for _, row in sorted(rows, key=lambda item: item[0]):
        for key, value in row.items():
            if key == "epoch" or value in (None, ""):
                continue
            try:
                history.setdefault(key, []).append(float(value))
            except (ValueError, TypeError):
                pass

    with open(HISTORY_PKL, "wb") as f:
        pickle.dump(history, f)

    plots = [
        ("binary_accuracy", "Binary Accuracy", "ISIC2018_DenseNet201_UNET_accuracy.png"),
        ("loss", "Binary Crossentropy Loss", "ISIC2018_DenseNet201_UNET_loss.png"),
        ("binary_iou", "IoU", "ISIC2018_DenseNet201_UNET_iou.png"),
        ("dice_coefficient", "Dice", "ISIC2018_DenseNet201_UNET_dice.png"),
        ("precision", "Precision", "ISIC2018_DenseNet201_UNET_precision.png"),
        ("recall", "Recall", "ISIC2018_DenseNet201_UNET_recall.png"),
    ]
    for key, ylabel, filename in plots:
        val_key = "val_" + key
        if key not in history or val_key not in history:
            print("Skipping missing metric plot:", key)
            continue
        plt.figure(figsize=(8, 5))
        plt.plot(history[key], label="Training")
        plt.plot(history[val_key], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title("ISIC2018 DenseNet201 + U-Net: " + ylabel)
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / filename, dpi=300)
        plt.close()


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    print("TensorFlow version:", tf.__version__)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print("GPU(s) available:", gpus)
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except (RuntimeError, ValueError) as exc:
                print("Could not change GPU memory growth:", exc)
    else:
        print("No GPU found; training on CPU.")

    # The uploaded data module indexes train, validation, and test folders
    # when imported; it does not load all image/mask arrays into RAM.
    from ISIC2018_combined_aug_load import (
        ImageMaskGenerator, train_images, train_masks, val_images, val_masks,
        DATA_DIR, file_sha256
    )

    train_generator = ImageMaskGenerator(
        train_images, train_masks,
        batch_size=BATCH_SIZE,
        target_shape=IMAGE_SIZE,
        mask_threshold=MASK_THRESHOLD,
        shuffle=True,
    )
    val_generator = ImageMaskGenerator(
        val_images, val_masks,
        batch_size=BATCH_SIZE,
        target_shape=IMAGE_SIZE,
        mask_threshold=MASK_THRESHOLD,
        shuffle=False,
    )

    x_check, y_check = train_generator[0]
    if x_check.shape[1:] != (224, 224, 3):
        raise ValueError("Training images do not have shape (224,224,3).")
    if y_check.shape[1:] != (224, 224, 1):
        raise ValueError("Training masks do not have shape (224,224,1).")
    print("Training images:", len(train_images), "batches:", len(train_generator))
    print("Validation images:", len(val_images), "batches:", len(val_generator))
    print("Batch image shape:", x_check.shape)
    print("Batch mask shape:", y_check.shape)

    train_steps = len(train_generator) // TRAIN_STEPS_DIVISOR
    if train_steps < 1:
        raise ValueError("Configured training steps must be at least one.")
    print("Training steps per epoch:", train_steps)
    print("Validation steps per epoch:", len(val_generator))

    config = {
        "dataset_manifest_sha256": file_sha256(DATA_DIR / "augmentation_manifest.csv"),
        "model": "DenseNet201_Binary_UNet", "batch_size": BATCH_SIZE,
        "image_size": list(IMAGE_SIZE), "mask_threshold": MASK_THRESHOLD,
        "training_pairs": len(train_images), "validation_pairs": len(val_images),
        "batches_per_epoch": len(train_generator), "optimizer": "Adamax",
        "steps_per_epoch": train_steps, "validation_steps": len(val_generator),
        "learning_rate": 0.001, "loss": "binary_crossentropy",
        "encoder_initialization": "imagenet", "freeze_encoder": True,
        "train_steps_divisor": TRAIN_STEPS_DIVISOR
    }
    if RUN_CONFIG.exists():
        with RUN_CONFIG.open(encoding="utf-8") as f:
            saved_config = json.load(f)
        if saved_config != config:
            raise RuntimeError("Run configuration differs. Do not mix datasets, batch sizes or training steps when resuming.")
    elif checkpoint_files() or HISTORY_CSV.exists() or BEST_MODEL.exists() or FINAL_MODEL.exists():
        raise RuntimeError("Existing outputs have no run configuration. Move them to a safe location first.")
    else:
        atomic_write_json(RUN_CONFIG, config)

    model, completed_epochs = load_resume_checkpoint(train_steps)
    if model is None:
        if BEST_MODEL.exists() or FINAL_MODEL.exists():
            raise RuntimeError(
                "Existing training outputs were found, but no resumable epoch "
                "checkpoint exists. Move old outputs out of the results directory before "
                "starting a new run to prevent mixing histories."
            )
        if HISTORY_CSV.exists():
            # Only a log from a failed first epoch save can be present here.
            # Back it up rather than allowing it to contaminate the new run.
            backup = HISTORY_CSV.with_name(HISTORY_CSV.stem + ".uncommitted.csv")
            if backup.exists():
                raise RuntimeError("Uncommitted log backup already exists; archive it before restarting.")
            os.replace(HISTORY_CSV, backup)
        print("No resume checkpoint: creating a new ImageNet-initialized DenseNet201 + U-Net.")
        model = unet_model(input_size=(224, 224, 3), num_classes=1)
    else:
        best_epoch = None
        if BEST_STATE.exists():
            with BEST_STATE.open(encoding="utf-8") as f:
                best_epoch = int(json.load(f)["epoch"])
            if best_epoch > completed_epochs:
                raise RuntimeError("Best model belongs to an epoch newer than the recoverable resume checkpoint. Inspect files before continuing.")
        reconcile_csv(completed_epochs)
        _, committed_rows = read_csv_rows()
        if [epoch for epoch, _ in committed_rows] != list(range(completed_epochs)):
            raise RuntimeError("Training history is missing committed epochs; restore the matching CSV before resuming.")
        best_epoch_zero, best_row = min(committed_rows, key=lambda item: float(item[1]["val_loss"]))
        if best_epoch_zero + 1 < completed_epochs:
            if (not BEST_MODEL.exists() or not BEST_STATE.exists() or best_epoch != best_epoch_zero + 1
                    or not np.isclose(read_best_loss(), float(best_row["val_loss"]), rtol=1e-7, atol=1e-12)):
                raise RuntimeError("Earlier validation-best model/state is missing or inconsistent; inspect before continuing.")

    saver = SaveResumeAndBest(train_steps, best_val_loss=read_best_loss())

    # If the last completed epoch checkpoint was saved but the process died
    # before best-model saving, recover the best from that checkpoint here.
    most_recent_loss = get_val_loss_for_epoch(completed_epochs)
    if completed_epochs and most_recent_loss is not None:
        saver.set_model(model)
        saver.save_best_if_better(most_recent_loss, completed_epochs)

    print("Completed epochs:", completed_epochs)
    print("Target total epochs:", EPOCHS)
    if completed_epochs >= EPOCHS:
        print("Target epoch count already reached; no training needed.")
        atomic_save_model(model, FINAL_MODEL)
        print("Exported final model from completed checkpoint.")
        export_history_and_plots()
        return

    callbacks = [
        # CSV before checkpoint means rows from an unfinished save can be
        # removed on the next run using the last valid checkpoint epoch.
        tf.keras.callbacks.CSVLogger(
            str(HISTORY_CSV), append=(completed_epochs > 0)
        ),
        saver,
    ]

    try:
        model.fit(
            train_generator,
            validation_data=val_generator,
            initial_epoch=completed_epochs,
            epochs=EPOCHS,
            callbacks=callbacks,
            shuffle=False,  # Sequence already shuffles training sample indices.
            steps_per_epoch=train_steps,  # Intentional reduced training epoch.
            # No validation_steps limit: validate on all 100 images.
            verbose=1,
            workers=1,
            use_multiprocessing=False,
            max_queue_size=2,
        )
    finally:
        # If interrupted, the CSV may include an uncheckpointed row.
        # Reconciliation is performed automatically on the next launch.
        # Keep a current plot/history export whenever possible.
        try:
            committed = checkpoint_files()
            reconcile_csv(committed[0][0] if committed else 0)
            export_history_and_plots()
        except Exception as exc:
            print("Could not export history/plots:", exc)

    atomic_save_model(model, FINAL_MODEL)
    print("\nTraining completed successfully through epoch", EPOCHS)
    print("Final model:", FINAL_MODEL)
    print("Best validation-loss model:", BEST_MODEL)
    print("Resume checkpoints: ISIC2018_DenseNet201_UNET_epoch_XXXX.h5")
    print("History CSV:", HISTORY_CSV)
    print("History pickle:", HISTORY_PKL)
    print("Accuracy, loss, IoU, and Dice plots:", RESULTS_DIR)


if __name__ == "__main__":
    main()
