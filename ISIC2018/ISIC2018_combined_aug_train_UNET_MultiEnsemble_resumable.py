"""Jointly fine-tune all five ISIC2018 decoders; native TF 2.10 checkpoints.

Batch size 6 and len(train_generator)//6 match the individual ISIC2018 runs.
All five models must fit together for training. Reduce batch size before a new
run if necessary; do not change configuration while resuming.
"""
import argparse
import csv
import os
import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from ISIC2018_UNET_MultiEnsemble_Joint_model import (
    RESULTS_DIR, IMAGE_SIZE, MASK_THRESHOLD, FINE_TUNE_LR, MODEL_NAME,
    CHECKPOINT_DIR, BEST_CHECKPOINT_DIR, SOURCE_MANIFEST, RUN_CONFIG,
    BEST_STATE, FINAL_STATE, FINAL_SAVEDMODEL_DIR, atomic_write_json, read_json,
    select_sources, build_joint_ensemble, make_checkpoint, restore_checkpoint,
    configure_gpu,
)

BATCH_SIZE = 6
EPOCHS = 100
KEEP_RECENT_CHECKPOINTS = 2
TRAIN_STEPS_DIVISOR = 6
EXPORT_FINAL_SAVEDMODEL = True
HISTORY_CSV = RESULTS_DIR / "ISIC2018_UltraSynthUNetJoint_UNET_training_log.csv"
HISTORY_PKL = RESULTS_DIR / "ISIC2018_UltraSynthUNetJoint_UNET_training_history.pkl"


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
        ("binary_accuracy", "Binary Accuracy", "ISIC2018_UltraSynthUNetJoint_UNET_accuracy.png"),
        ("loss", "Binary Crossentropy Loss", "ISIC2018_UltraSynthUNetJoint_UNET_loss.png"),
        ("binary_iou", "IoU", "ISIC2018_UltraSynthUNetJoint_UNET_iou.png"),
        ("dice_coefficient", "Dice", "ISIC2018_UltraSynthUNetJoint_UNET_dice.png"),
        ("precision", "Precision", "ISIC2018_UltraSynthUNetJoint_UNET_precision.png"),
        ("recall", "Recall", "ISIC2018_UltraSynthUNetJoint_UNET_recall.png"),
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
        plt.title("ISIC2018 UltraSynthUNetJoint U-Net: " + ylabel)
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / filename, dpi=300)
        plt.close()


class SaveResumeAndBest(tf.keras.callbacks.Callback):
    def __init__(self, checkpoint, recent_manager, best_manager, train_steps):
        super().__init__()
        self.ckpt = checkpoint
        self.recent_manager = recent_manager
        self.best_manager = best_manager
        self.train_steps = train_steps
        self.best_val_loss = float('inf')
        if best_manager.latest_checkpoint:
            self.best_val_loss = float(tf.train.load_variable(best_manager.latest_checkpoint,
                'validation_loss/.ATTRIBUTES/VARIABLE_VALUE'))
            epoch = int(tf.train.load_variable(best_manager.latest_checkpoint,
                'completed_epochs/.ATTRIBUTES/VARIABLE_VALUE'))
            atomic_write_json(BEST_STATE, dict(epoch=epoch, val_loss=self.best_val_loss,
                                               checkpoint=best_manager.latest_checkpoint))

    def save_best_if_better(self, loss, epoch):
        if np.isfinite(loss) and loss < self.best_val_loss:
            path = self.best_manager.save(checkpoint_number=epoch)
            self.best_val_loss = float(loss)
            atomic_write_json(BEST_STATE, dict(epoch=epoch, val_loss=float(loss), checkpoint=path))
            print('Saved best validation checkpoint:', path)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        completed = epoch + 1
        if int(self.model.optimizer.iterations.numpy()) != completed * self.train_steps:
            raise RuntimeError('Unexpected optimizer iteration count; checkpoint not committed.')
        loss = float(logs['val_loss'])
        if not np.isfinite(loss) or not all(np.isfinite(float(v)) for v in logs.values()):
            raise RuntimeError('Nonfinite metrics; checkpoint not committed.')
        self.ckpt.completed_epochs.assign(completed)
        self.ckpt.validation_loss.assign(loss)
        path = self.recent_manager.save(checkpoint_number=completed)
        print('Saved resumable native TensorFlow checkpoint:', path)
        self.save_best_if_better(loss, completed)


def export_savedmodel(model):
    if FINAL_SAVEDMODEL_DIR.exists():
        raise FileExistsError(f'SavedModel already exists: {FINAL_SAVEDMODEL_DIR}. Move it aside before re-exporting.')
    model.save(str(FINAL_SAVEDMODEL_DIR), save_format='tf', include_optimizer=False)
    print('Saved complete inference model:', FINAL_SAVEDMODEL_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-savedmodel', action='store_true', help='Export complete inference model after training.')
    parser.add_argument('--cpu', action='store_true', help='Use system RAM and CPU instead of GPU (slow).')
    args = parser.parse_args()
    configure_gpu(args.cpu)
    tf.keras.utils.set_random_seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    from ISIC2018_combined_aug_load import (DATA_DIR, file_sha256, ImageMaskGenerator,
                                           train_images, train_masks, val_images, val_masks)
    if len(train_images) != 31128 or len(val_images) != 100:
        raise ValueError('Expected 31,128 prepared training pairs and 100 validation pairs.')
    train_generator = ImageMaskGenerator(train_images, train_masks, batch_size=BATCH_SIZE,
        target_shape=IMAGE_SIZE, mask_threshold=MASK_THRESHOLD, shuffle=True)
    val_generator = ImageMaskGenerator(val_images, val_masks, batch_size=BATCH_SIZE,
        target_shape=IMAGE_SIZE, mask_threshold=MASK_THRESHOLD, shuffle=False)
    x, y = train_generator[0]
    if x.shape[1:] != (*IMAGE_SIZE, 3) or y.shape[1:] != (*IMAGE_SIZE, 1):
        raise ValueError('Unexpected training image/mask shape.')
    train_steps = len(train_generator) // TRAIN_STEPS_DIVISOR
    if train_steps < 1:
        raise ValueError('Training steps must be positive.')
    print('Training images:', len(train_images), 'batches:', len(train_generator))
    print('Validation images:', len(val_images), 'batches:', len(val_generator))
    print('Batch image shape:', x.shape, 'batch mask shape:', y.shape)
    print('Training steps per epoch:', train_steps)
    print('Validation steps per epoch:', len(val_generator))
    del x, y
    manifest_hash = file_sha256(DATA_DIR / 'augmentation_manifest.csv')
    config = dict(dataset_manifest_sha256=manifest_hash, model=MODEL_NAME,
        batch_size=BATCH_SIZE, image_size=list(IMAGE_SIZE), mask_threshold=MASK_THRESHOLD,
        training_pairs=len(train_images), validation_pairs=len(val_images),
        steps_per_epoch=train_steps, validation_steps=len(val_generator),
        train_steps_divisor=TRAIN_STEPS_DIVISOR, optimizer='Adamax', learning_rate=FINE_TUNE_LR,
        loss='binary_crossentropy', freeze_encoder=True, fusion='equal probability average', seed=42)
    existing_ckpt = tf.train.latest_checkpoint(str(CHECKPOINT_DIR))
    if RUN_CONFIG.exists():
        if read_json(RUN_CONFIG) != config:
            raise RuntimeError('Run configuration differs; use a new results directory for a changed batch size or protocol.')
    elif existing_ckpt or HISTORY_CSV.exists() or SOURCE_MANIFEST.exists():
        raise RuntimeError('Existing outputs have no run config. Inspect them before restarting.')
    sources = select_sources(manifest_hash, file_sha256, require_existing=bool(existing_ckpt))
    if not RUN_CONFIG.exists():
        atomic_write_json(RUN_CONFIG, config)
    if not SOURCE_MANIFEST.exists():
        atomic_write_json(SOURCE_MANIFEST, sources)
    model = build_joint_ensemble(sources)
    ckpt = make_checkpoint(model)
    recent = tf.train.CheckpointManager(ckpt, str(CHECKPOINT_DIR), max_to_keep=KEEP_RECENT_CHECKPOINTS, checkpoint_name='epoch')
    best = tf.train.CheckpointManager(ckpt, str(BEST_CHECKPOINT_DIR), max_to_keep=1, checkpoint_name='best')
    if recent.latest_checkpoint:
        completed = restore_checkpoint(model, ckpt, recent.latest_checkpoint, train_steps)
        reconcile_csv(completed)
        _, rows = read_csv_rows()
        if {epoch for epoch, _ in rows} != set(range(completed)):
            raise RuntimeError('Training CSV does not contain every committed epoch. Restore the original log.')
    else:
        if (list(CHECKPOINT_DIR.glob('*.index')) or best.latest_checkpoint or FINAL_STATE.exists()
                or BEST_STATE.exists()):
            raise RuntimeError('Existing checkpoint artifacts but no valid resume checkpoint; inspect the run directory.')
        # CSVLogger can leave a header or a row if the first epoch checkpoint failed.
        if HISTORY_CSV.exists():
            backup = HISTORY_CSV.with_name(HISTORY_CSV.stem + '_uncommitted.csv')
            if backup.exists():
                raise RuntimeError('Uncommitted CSV backup already exists; move it aside first.')
            os.replace(str(HISTORY_CSV), str(backup))
        completed = 0
        print('Starting from five independently trained final H5 models.')
    saver = SaveResumeAndBest(ckpt, recent, best, train_steps)
    if completed:
        # Recover a best save interrupted after the recent checkpoint was committed.
        saver.save_best_if_better(float(ckpt.validation_loss.numpy()), completed)
    print('Completed epochs:', completed, 'target total epochs:', EPOCHS)
    if completed > EPOCHS:
        raise RuntimeError('Checkpoint exceeds target epoch count.')
    if completed < EPOCHS:
        callbacks = [tf.keras.callbacks.CSVLogger(str(HISTORY_CSV), append=completed > 0), saver]
        try:
            model.fit(train_generator, validation_data=val_generator,
                initial_epoch=completed, epochs=EPOCHS, callbacks=callbacks,
                shuffle=False, steps_per_epoch=train_steps, verbose=1,
                workers=1, use_multiprocessing=False, max_queue_size=2)
        except tf.errors.ResourceExhaustedError:
            print('GPU/RAM exhausted. All five branches must be resident for joint training. '
                  'Do not alter an existing checkpoint configuration; use a new run if changing batch size.')
            raise
        finally:
            committed = int(ckpt.completed_epochs.numpy())
            # Only publish plots for successfully committed epochs, using on-disk checkpoint state.
            latest = recent.latest_checkpoint
            if latest:
                committed = int(tf.train.load_variable(latest, 'completed_epochs/.ATTRIBUTES/VARIABLE_VALUE'))
            else:
                committed = 0
            reconcile_csv(committed)
            export_history_and_plots()
    if int(ckpt.completed_epochs.numpy()) != EPOCHS or not recent.latest_checkpoint:
        raise RuntimeError('Training did not reach the requested final epoch.')
    atomic_write_json(FINAL_STATE, dict(epoch=EPOCHS, checkpoint=recent.latest_checkpoint,
                                       optimizer_iterations=int(model.optimizer.iterations.numpy())))
    export_history_and_plots()
    print('Final checkpoint:', recent.latest_checkpoint)
    print('Best checkpoint:', best.latest_checkpoint)
    if EXPORT_FINAL_SAVEDMODEL or args.export_savedmodel:
        export_savedmodel(model)


if __name__ == '__main__':
    main()
