"""OPTIONAL: jointly fine-tune the U-Net DECODERS of five pretrained models.

This is NOT required by the original UltraSynthUNet probability-average design.
Use HAM10000_UNET_MultiEnsemble_Average_Evaluate.py first for that design.

This file adapts the user's original ResNet50V2 resumable training workflow:
- memory-efficient ImageMaskGenerator (no X_train first-batch mistake)
- binary cross-entropy + same five segmentation metrics
- encoder layers frozen, decoder layers jointly trained
- every batch each epoch (no //6)
- TensorFlow-native model + optimizer checkpoints, CSV, plots

WARNING: FIVE full encoders and decoders must fit simultaneously in memory.
Joint training and checkpoint saving can require substantial VRAM, RAM,
time, and storage. If this does not fit, use the fixed average evaluator instead.
Requires the five individual trained .h5 files and TensorFlow 2.10/Keras.

Note: A native TensorFlow checkpoint is a prefix with .index and .data files,
not a single combined .h5 model. Optional SavedModel export can be enabled
with EXPORT_FINAL_SAVEDMODEL=True (directory on disk).
"""



import csv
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

from HAM10000_UNET_model import binary_iou, dice_coefficient

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 2  # Keep the working setting; reduce to 1-2 if GPU runs out of memory.
FINE_TUNE_LR = 0.0001  # Lower than single-model training for joint fine-tuning.
MASK_THRESHOLD = 128
EPOCHS = 100  # Total target, NOT additional epochs after resume.
KEEP_RECENT_CHECKPOINTS = 2

RESULTS_DIR = Path(r"E:\HAM10000_seg\Weights\UltraSynthUNet_Joint")
CHECKPOINT_DIR = RESULTS_DIR / "tf_resume_checkpoints"
BEST_CHECKPOINT_DIR = RESULTS_DIR / "tf_best_checkpoint"
BEST_STATE = RESULTS_DIR / "HAM10000_UltraSynthUNetJoint_UNET_best_state.json"
FINAL_STATE = RESULTS_DIR / "HAM10000_UltraSynthUNetJoint_UNET_final_state.json"
HISTORY_CSV = RESULTS_DIR / "HAM10000_UltraSynthUNetJoint_UNET_training_log.csv"
HISTORY_PKL = RESULTS_DIR / "UltraSynthUNetJoint_UNET_training_history.pkl"

# Optional full-model export using TensorFlow SavedModel (DIRECTORY, not .h5).
# Leave False for low-memory environments; TensorFlow checkpoints above are
# sufficient for resuming and for reconstructing the trained model.
EXPORT_FINAL_SAVEDMODEL = True
FINAL_SAVEDMODEL_DIR = RESULTS_DIR / "HAM10000_UltraSynthUNetJoint_SavedModel"


# --------------------------------------------------
# PRETRAINED INDIVIDUAL BRANCHES
# --------------------------------------------------
# Uses the output folders from the actual uploaded single-model scripts.
# The _best.h5 checkpoint is selected by VALIDATION loss, never test scores.
# If you intentionally want final-epoch models, replace the ordering below.
MODEL_CANDIDATES = {
    "DenseNet121": [
        r"E:\HAM10000_seg\Weights\DenseNet121\HAM10000_DenseNet121_UNET_best.h5",
        r"E:\HAM10000_seg\Weights\DenseNet121\HAM10000_DenseNet121_UNET.h5",
        r"E:\HAM10000_seg\Weights\HAM10000_DenseNet121_UNET.h5",
    ],
    "DenseNet169": [
        r"E:\HAM10000_seg\Weights\DenseNet169\HAM10000_DenseNet169_UNET_best.h5",
        r"E:\HAM10000_seg\Weights\DenseNet169\HAM10000_DenseNet169_UNET.h5",
        r"E:\HAM10000_seg\Weights\HAM10000_DenseNet169_UNET.h5",
    ],
    "DenseNet201": [
        r"E:\HAM10000_seg\Weights\DenseNet201\HAM10000_DenseNet201_UNET_best.h5",
        r"E:\HAM10000_seg\Weights\DenseNet201\HAM10000_DenseNet201_UNET.h5",
        r"E:\HAM10000_seg\Weights\HAM10000_DenseNet201_UNET.h5",
    ],
    "NASNetLarge": [
        r"E:\HAM10000_seg\Weights\NasNetLarge\HAM10000_NasNetLarge_UNET_best.h5",
        r"E:\HAM10000_seg\Weights\NASNetLarge\HAM10000_NASNetLarge_UNET_best.h5",
        r"E:\HAM10000_seg\Weights\NasNetLarge\HAM10000_NasNetLarge_UNET.h5",
        r"E:\HAM10000_seg\Weights\NASNetLarge\HAM10000_NASNetLarge_UNET.h5",
        r"E:\HAM10000_seg\Weights\HAM10000_NasNetLarge_UNET.h5",
        r"E:\HAM10000_seg\Weights\HAM10000_NASNetLarge_UNET.h5",
    ],
    "ResNet50V2": [
        r"E:\HAM10000_seg\Weights\ResNet50V2\HAM10000_ResNet50V2_UNET_best.h5",
        r"E:\HAM10000_seg\Weights\ResNet50V2\HAM10000_ResNet50V2_UNET.h5",
        r"E:\HAM10000_seg\Weights\HAM10000_ResNet50V2_UNET.h5",
    ],
}


def select_sources():
    selected = {}
    errors = []
    for name, candidates in MODEL_CANDIDATES.items():
        found = next((Path(p) for p in candidates if Path(p).is_file()), None)
        if found is None:
            errors.append("{}:\n  {}".format(name, "\n  ".join(candidates)))
        else:
            selected[name] = found
            print("Using {}: {}".format(name, found))
    if errors:
        raise FileNotFoundError(
            "Missing pretrained branch models. Update MODEL_CANDIDATES if "
            "your .h5 files are elsewhere:\n" + "\n".join(errors)
        )
    return selected


def build_joint_ensemble(source_paths):
    # In contrast to fixed averaging, this option FINE-TUNES the decoder
    # weights of all five branches jointly. Encoders remain frozen.
    # It is a *different experimental model* from fixed probability averaging.
    branches = []
    for name, path in source_paths.items():
        original = tf.keras.models.load_model(str(path), compile=False)
        if tuple(original.input_shape[1:]) != (224, 224, 3):
            raise ValueError("{} input shape mismatch: {}".format(name, original.input_shape))
        if tuple(original.output_shape[1:]) != (224, 224, 1):
            raise ValueError("{} is not binary segmentation: {}".format(name, original.output_shape))
        last = original.layers[-1]
        if getattr(getattr(last, 'activation', None), '__name__', None) != 'sigmoid':
            raise ValueError("{} output must use sigmoid probabilities.".format(name))

        # Wrap each branch with its own top-level name to avoid collisions.
        branch = tf.keras.models.Model(
            inputs=original.inputs, outputs=original.outputs,
            name="{}_UNet_branch".format(name),
        )
        branch.trainable = True
        # Only trained U-Net decoder and final mask layers get gradients.
        # Freeze all encoder layers and their batch-normalization statistics.
        for layer in branch.layers:
            layer.trainable = (
                layer.name.startswith('decoder')
                or layer.name == 'binary_segmentation_mask'
            )
        n_trainable = len(branch.trainable_weights)
        if n_trainable == 0:
            raise ValueError("No trainable decoder weights found for {}".format(name))
        print("{}: {} trainable decoder variables".format(name, n_trainable))
        branches.append(branch)

    model_input = tf.keras.layers.Input(shape=(224, 224, 3), name='ensemble_rgb_input')
    five_probs = [branch(model_input) for branch in branches]
    output = tf.keras.layers.Average(name='equal_weight_probability_average')(five_probs)
    model = tf.keras.models.Model(
        inputs=model_input, outputs=output, name='UltraSynthUNet_JointFineTune'
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adamax(learning_rate=FINE_TUNE_LR),
        loss='binary_crossentropy',
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name='binary_accuracy'),
            binary_iou,
            dice_coefficient,
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ],
    )
    print('Ensemble inputs:', model.input_shape, 'outputs:', model.output_shape)
    print('Trainable variables:', len(model.trainable_weights))
    return model


# --------------------------------------------------
# FILE HELPERS
# --------------------------------------------------

def export_savedmodel_if_requested(model):
    """Optional TensorFlow SavedModel export; avoids HDF5 name collisions."""
    if not EXPORT_FINAL_SAVEDMODEL:
        return
    if FINAL_SAVEDMODEL_DIR.exists():
        print("SavedModel directory already exists; skipping export:", FINAL_SAVEDMODEL_DIR)
        return
    print("Exporting complete joint ensemble as TensorFlow SavedModel...")
    # Directory-based SavedModel is distinct from a legacy .h5 file.
    model.save(str(FINAL_SAVEDMODEL_DIR), save_format="tf", include_optimizer=True)
    print("Exported SavedModel:", FINAL_SAVEDMODEL_DIR)


def atomic_write_json(path, payload):
    temp_path = path.with_suffix(".tmp.json")
    try:
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(str(temp_path), str(path))
    finally:
        if temp_path.exists():
            temp_path.unlink()


def read_best_loss(best_manager):
    """Validation loss of the best fully committed TensorFlow checkpoint."""
    if not best_manager.latest_checkpoint or not BEST_STATE.exists():
        return float("inf")
    try:
        with open(BEST_STATE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return float(data["val_loss"])
    except (ValueError, TypeError, OSError, KeyError):
        return float("inf")


def archive_stale_log_before_fresh_start():
    """Preserve logs from the earlier failed HDF5 run, if there is no TF ckpt."""
    if not HISTORY_CSV.exists():
        return
    backup = HISTORY_CSV.with_name(HISTORY_CSV.stem + "_before_TF_checkpoint_fix.csv")
    if backup.exists():
        raise RuntimeError(
            "An old training log and its backup both exist, but no TF checkpoint "
            "was found. Move them aside manually before starting a new run."
        )
    os.replace(str(HISTORY_CSV), str(backup))
    print("Preserved old (uncommitted) training CSV at:", backup)


def make_tf_checkpoint(model):
    """Object-based checkpoint includes ALL weights, optimizer, and epoch."""
    ckpt = tf.train.Checkpoint(
        model=model,
        optimizer=model.optimizer,
        completed_epochs=tf.Variable(
            0, dtype=tf.int64, trainable=False, name="completed_epochs"
        ),
    )
    recent = tf.train.CheckpointManager(
        ckpt, str(CHECKPOINT_DIR), max_to_keep=KEEP_RECENT_CHECKPOINTS,
        checkpoint_name="epoch",
    )
    best = tf.train.CheckpointManager(
        ckpt, str(BEST_CHECKPOINT_DIR), max_to_keep=1,
        checkpoint_name="best",
    )
    return ckpt, recent, best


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


# --------------------------------------------------
# EPOCH-LEVEL FULL-MODEL CHECKPOINTS
# --------------------------------------------------

class SaveResumeAndBest(tf.keras.callbacks.Callback):
    """Save native TF checkpoints without serializing duplicate HDF5 names."""
    def __init__(self, checkpoint, recent_manager, best_manager,
                 best_val_loss=float("inf")):
        super().__init__()
        self.ckpt = checkpoint
        self.recent_manager = recent_manager
        self.best_manager = best_manager
        self.best_val_loss = best_val_loss

    def save_best_if_better(self, val_loss, completed_epochs):
        if val_loss is None or not np.isfinite(val_loss):
            return
        if val_loss < self.best_val_loss or not self.best_manager.latest_checkpoint:
            path = self.best_manager.save(checkpoint_number=completed_epochs)
            atomic_write_json(
                BEST_STATE,
                {"epoch": completed_epochs, "val_loss": float(val_loss),
                 "checkpoint": path},
            )
            self.best_val_loss = float(val_loss)
            print("Saved new BEST TensorFlow checkpoint:", path,
                  "(val_loss={:.6f})".format(val_loss))

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        completed_epochs = epoch + 1
        self.ckpt.completed_epochs.assign(completed_epochs)

        # Manager writes a native TensorFlow checkpoint containing weights,
        # optimizer state and completed_epochs, not an HDF5 model.
        path = self.recent_manager.save(checkpoint_number=completed_epochs)
        print("Saved resumable TensorFlow checkpoint:", path)
        self.save_best_if_better(logs.get("val_loss"), completed_epochs)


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
        ("binary_accuracy", "Binary Accuracy", "HAM10000_UltraSynthUNetJoint_UNET_accuracy.png"),
        ("loss", "Binary Crossentropy Loss", "HAM10000_UltraSynthUNetJoint_UNET_loss.png"),
        ("binary_iou", "IoU", "HAM10000_UltraSynthUNetJoint_UNET_iou.png"),
        ("dice_coefficient", "Dice", "HAM10000_UltraSynthUNetJoint_UNET_dice.png"),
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
        plt.title("HAM10000 UltraSynthUNetJoint U-Net: " + ylabel)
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
    from HAM10000_combined_aug_load import (
        ImageMaskGenerator, train_images, train_masks, val_images, val_masks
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
    print("Batch size:", BATCH_SIZE)
    print("All batches will be used each epoch (no extra division by batch size).")
    print("Batch image shape:", x_check.shape)
    print("Batch mask shape:", y_check.shape)

    # Rebuild the same five branches from their original individual .h5 files.
    # Native TensorFlow checkpoints restore their fine-tuned weights and Adamax
    # optimizer state in the exact same model/optimizer object structure.
    source_manifest_path = RESULTS_DIR / "source_models.json"
    if source_manifest_path.exists():
        with open(source_manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        source_paths = {key: Path(value)
                        for key, value in manifest["source_models"].items()}
        if not all(p.is_file() for p in source_paths.values()):
            raise FileNotFoundError(
                "Some original source model files listed in source_models.json "
                "are missing. Restore the same .h5 files before resuming."
            )
        print("Using original source-model manifest to rebuild ensemble.")
    else:
        source_paths = select_sources()
        atomic_write_json(
            source_manifest_path,
            {"fusion": "equal probability average",
             "training": "joint decoder fine-tuning",
             "source_models": {key: str(value) for key, value in source_paths.items()},
             "batch_size": BATCH_SIZE, "learning_rate": FINE_TUNE_LR},
        )

    print("Building joint ensemble from the five pretrained .h5 branches...")
    model = build_joint_ensemble(source_paths)
    if model.name != "UltraSynthUNet_JointFineTune":
        raise RuntimeError("Unexpected model architecture: " + model.name)
    print("Model:", model.name)
    print("Model input:", model.input_shape, "output:", model.output_shape)

    ckpt, recent_manager, best_manager = make_tf_checkpoint(model)
    if recent_manager.latest_checkpoint:
        checkpoint_path = recent_manager.latest_checkpoint
        print("Restoring native TensorFlow checkpoint:", checkpoint_path)
        status = ckpt.restore(checkpoint_path)
        status.assert_existing_objects_matched()
        completed_epochs = int(ckpt.completed_epochs.numpy())
        if completed_epochs <= 0:
            raise RuntimeError("The restored checkpoint has an invalid epoch counter.")
        print("Resuming after completed epoch:", completed_epochs)
        print("Restored optimizer iterations:", int(model.optimizer.iterations.numpy()))
        reconcile_csv(completed_epochs)
    else:
        # If a checkpoint save was interrupted, avoid silently discarding it.
        if CHECKPOINT_DIR.exists() and list(CHECKPOINT_DIR.glob("epoch-*.index")):
            raise RuntimeError(
                "TF checkpoint index files exist without a valid checkpoint "
                "manifest. Inspect tf_resume_checkpoints before restarting."
            )
        if best_manager.latest_checkpoint:
            raise RuntimeError(
                "A best TensorFlow checkpoint exists but there is no resumable "
                "checkpoint. Inspect checkpoint folders rather than mixing runs."
            )
        completed_epochs = 0
        archive_stale_log_before_fresh_start()
        print("No valid TensorFlow checkpoint. Beginning from five pretrained branches.")

    saver = SaveResumeAndBest(
        checkpoint=ckpt,
        recent_manager=recent_manager,
        best_manager=best_manager,
        best_val_loss=read_best_loss(best_manager),
    )

    # If a last-epoch checkpoint was committed but best-save was interrupted,
    # recover the best checkpoint using the corresponding committed CSV row.
    most_recent_loss = get_val_loss_for_epoch(completed_epochs)
    if completed_epochs and most_recent_loss is not None:
        saver.save_best_if_better(most_recent_loss, completed_epochs)

    print("Completed epochs:", completed_epochs)
    print("Target total epochs:", EPOCHS)
    if completed_epochs >= EPOCHS:
        print("Target epoch count already reached; no training needed.")
        atomic_write_json(
            FINAL_STATE, {"epoch": completed_epochs,
                          "checkpoint": recent_manager.latest_checkpoint},
        )
        export_history_and_plots()
        export_savedmodel_if_requested(model)
        return

    callbacks = [
        # CSVLogger writes before the checkpoint callback; on interrupted
        # checkpoint saving, uncommitted rows are trimmed at resume.
        tf.keras.callbacks.CSVLogger(
            str(HISTORY_CSV), append=(completed_epochs > 0)
        ),
        saver,
    ]

    try:
        # Sequence generators already define all batches in __len__.
        # Do NOT divide their lengths again by BATCH_SIZE.
        model.fit(
            train_generator,
            validation_data=val_generator,
            initial_epoch=completed_epochs,
            epochs=EPOCHS,
            callbacks=callbacks,
            steps_per_epoch=len(train_generator)//6,
            validation_steps=len(val_generator)//6,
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
            export_history_and_plots()
        except Exception as exc:
            print("Could not export history/plots:", exc)

    # The last completed epoch has already been committed by the callback.
    atomic_write_json(
        FINAL_STATE,
        {"epoch": EPOCHS, "checkpoint": recent_manager.latest_checkpoint},
    )
    export_savedmodel_if_requested(model)
    print("\nTraining completed successfully through epoch", EPOCHS)
    print("Final TensorFlow checkpoint:", recent_manager.latest_checkpoint)
    print("Best validation checkpoint:", best_manager.latest_checkpoint)
    print("Best validation metadata:", BEST_STATE)
    print("History CSV:", HISTORY_CSV)
    print("History pickle:", HISTORY_PKL)
    print("Accuracy, loss, IoU, and Dice plots:", RESULTS_DIR)


if __name__ == "__main__":
    main()
