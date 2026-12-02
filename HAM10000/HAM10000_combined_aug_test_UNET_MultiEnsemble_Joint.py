"""Evaluate the final joint UltraSynthUNet SavedModel (TensorFlow 2.10).

Adapted from the original ResNet50V2 U-Net test script. Two inference
passes preserve the Keras training-style and image/dataset-wide metrics.
No fitting, checkpoint modification, or optimizer restoration is required.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without needing an interactive window.
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from HAM10000_UNET_model import binary_iou, dice_coefficient

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

WEIGHTS_DIR = Path(r"E:\HAM10000_seg\Weights")
MODEL_PATH = WEIGHTS_DIR / "HAM10000_UltraSynthUNetJoint_SavedModel"
RESULTS_DIR = WEIGHTS_DIR / "Test_Results_Final_SavedModel"

# This evaluates the exported FINAL epoch, not the best-validation checkpoint.
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 2  # Five branches at once; increase to 2 or 6 only if memory permits.
MASK_THRESHOLD = 128
THRESHOLD = 0.5
EPSILON = 1e-7
SAMPLE_PREVIEWS_PER_CLASS = 1


def select_model_path():
    if not MODEL_PATH.is_dir() or not (MODEL_PATH / "saved_model.pb").is_file():
        raise FileNotFoundError(f"Complete SavedModel directory not found: {MODEL_PATH}")
    if not (MODEL_PATH / "variables" / "variables.index").is_file():
        raise FileNotFoundError(f"SavedModel variable index missing: {MODEL_PATH}")
    return MODEL_PATH


def make_empty_stats():
    return dict(samples=0, tp=0, fp=0, tn=0, fn=0,
                sum_iou=0.0, sum_dice=0.0)


def safe_divide(numerator, denominator, empty_value=0.0):
    return float(numerator / denominator) if denominator else float(empty_value)


def summarized_metrics(stats):
    tp, fp, tn, fn = (stats[name] for name in ("tp", "fp", "tn", "fn"))
    count = stats["samples"]
    return {
        "images": int(count),
        "mean_image_iou": safe_divide(stats["sum_iou"], count),
        "mean_image_dice": safe_divide(stats["sum_dice"], count),
        "global_iou": safe_divide(tp, tp + fp + fn, empty_value=1.0),
        "global_dice": safe_divide(2 * tp, 2 * tp + fp + fn, empty_value=1.0),
        "pixel_accuracy": safe_divide(tp + tn, tp + fp + tn + fn),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def save_example(image, mask_true, mask_pred, probabilities, class_name, filename):
    """Save one 4-panel qualitative prediction for a diagnosis folder."""
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    axes[0].imshow(image)  # Loader already provides RGB values in [0, 1].
    axes[0].set_title("Input")
    axes[1].imshow(mask_true, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")
    axes[2].imshow(mask_pred, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Prediction (>= 0.5)")
    axes[3].imshow(probabilities, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Predicted probability")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Folder {class_name}: {filename}", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"example_class_{class_name}.png", dpi=170)
    plt.close(fig)


def save_bar_plot(keras_results):
    keys = ["binary_accuracy", "binary_iou", "dice_coefficient",
            "precision", "recall"]
    labels = ["Pixel accuracy", "IoU", "Dice", "Precision", "Recall"]
    values = [keras_results[name] for name in keys]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values)
    ax.set_title("Test results (same Keras metrics as training)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, min(value + 0.015, 1.02),
                f"{value:.4f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "test_metrics.png", dpi=300)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("TensorFlow version:", tf.__version__)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print("GPU(s) found:", gpus)
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except (RuntimeError, ValueError) as exc:
                print("GPU memory-growth setting not changed:", exc)
    else:
        print("GPU not detected; evaluation will use CPU.")

    # The uploaded loader creates test_generator with shuffle=False.
    # Importing it also indexes train/val folders and prints their counts,
    # but does NOT train on those splits or load whole datasets into RAM.
    from HAM10000_combined_aug_load import (
        ImageMaskGenerator, test_images, test_masks
    )
    test_generator = ImageMaskGenerator(
        test_images, test_masks,
        batch_size=BATCH_SIZE,
        target_shape=IMAGE_SIZE,
        mask_threshold=MASK_THRESHOLD,
        shuffle=False,
    )

    if test_generator.shuffle:
        raise ValueError("Test generator MUST use shuffle=False.")
    if len(test_images) != len(test_masks):
        raise ValueError("Test image/mask path counts do not match.")
    if not test_images:
        raise ValueError("No test images found.")

    x_check, y_check = test_generator[0]
    if x_check.shape[1:] != (224, 224, 3) or y_check.shape[1:] != (224, 224, 1):
        raise ValueError(
            f"Unexpected test shapes: {x_check.shape}, {y_check.shape}"
        )

    model_path = select_model_path()
    print("\nLoading trained model:", model_path)
    # compile=False loads the SavedModel without restoring its training optimizer.
    # Recompile ONLY for evaluation, matching the original training model.
    # The saved weights are unchanged; there is no additional training.
    model = tf.keras.models.load_model(str(model_path), compile=False)
    if model.name != "UltraSynthUNet_JointFineTune":
        raise ValueError(f"Unexpected model name: {model.name}")
    print("Model name:", model.name)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    if model.input_shape[1:] != (224, 224, 3) or model.output_shape[1:] != (224, 224, 1):
        raise ValueError(
            f"Wrong model shapes: {model.input_shape} -> {model.output_shape}"
        )
    model.compile(
        optimizer=tf.keras.optimizers.Adamax(learning_rate=0.0001),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            binary_iou,
            dice_coefficient,
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    print("\nEvaluating", len(test_images), "test images in",
          len(test_generator), "batches; batch size:", test_generator.batch_size)
    print("Mask/prediction threshold:", THRESHOLD)

    # --------------------------------------------------
    # 1) Exactly the same compiled metrics as training
    # --------------------------------------------------
    keras_results = model.evaluate(
        test_generator, verbose=1, return_dict=True,
        workers=1, use_multiprocessing=False, max_queue_size=2,
    )
    keras_results = {name: float(value) for name, value in keras_results.items()}

    print("\n=== MODEL.EVALUATE: SAME METRICS AS TRAINING ===")
    for name, value in keras_results.items():
        print(f"{name:>18}: {value:.6f}")

    # --------------------------------------------------
    # 2) Memory-efficient additional segmentation metrics
    # --------------------------------------------------
    # Training IoU/Dice custom functions first average within each batch.
    # Keras then averages these batch scores, so final short batches can
    # cause a tiny difference from the true image-weighted average.
    # We report both, clearly labelled, without storing predictions.

    all_stats = make_empty_stats()
    by_class = defaultdict(make_empty_stats)
    example_counts = defaultdict(int)
    per_image_rows = []

    for batch_number in range(len(test_generator)):
        x_batch, y_batch = test_generator[batch_number]
        probability_batch = np.asarray(model.predict_on_batch(x_batch))

        if probability_batch.shape != y_batch.shape:
            raise ValueError(
                f"Prediction shape {probability_batch.shape} differs from "
                f"mask shape {y_batch.shape}"
            )

        if not np.isfinite(probability_batch).all():
            raise ValueError(f"Non-finite predictions in batch {batch_number + 1}.")
        if probability_batch.min() < -1e-6 or probability_batch.max() > 1.0 + 1e-6:
            raise ValueError(f"Predictions are not probabilities in batch {batch_number + 1}.")

        true = y_batch[..., 0] >= 0.5
        predicted = probability_batch[..., 0] >= THRESHOLD

        tp = np.count_nonzero(true & predicted, axis=(1, 2))
        fp = np.count_nonzero(~true & predicted, axis=(1, 2))
        fn = np.count_nonzero(true & ~predicted, axis=(1, 2))
        tn = np.count_nonzero(~true & ~predicted, axis=(1, 2))

        # The epsilon matches the metric functions in HAM10000_UNET_model.py.
        image_iou = (tp + EPSILON) / (tp + fp + fn + EPSILON)
        image_dice = (2 * tp + EPSILON) / (
            2 * tp + fp + fn + EPSILON
        )

        for j in range(len(x_batch)):
            # shuffle=False ensures the generator and image paths are aligned.
            sample_index = int(test_generator.indices[
                batch_number * test_generator.batch_size + j
            ])
            path = Path(test_images[sample_index])
            class_name = path.parent.parent.name  # test/0/Images/file.jpg

            for stats in (all_stats, by_class[class_name]):
                stats["samples"] += 1
                stats["tp"] += int(tp[j])
                stats["fp"] += int(fp[j])
                stats["fn"] += int(fn[j])
                stats["tn"] += int(tn[j])
                stats["sum_iou"] += float(image_iou[j])
                stats["sum_dice"] += float(image_dice[j])

            per_image_rows.append({
                "class_folder": class_name,
                "image_file": path.name,
                "iou": f"{image_iou[j]:.8f}",
                "dice": f"{image_dice[j]:.8f}",
                "true_lesion_pixels": int(tp[j] + fn[j]),
                "predicted_lesion_pixels": int(tp[j] + fp[j]),
            })

            if example_counts[class_name] < SAMPLE_PREVIEWS_PER_CLASS:
                save_example(
                    x_batch[j], true[j], predicted[j],
                    probability_batch[j, ..., 0],
                    class_name, path.name
                )
                example_counts[class_name] += 1

        if (batch_number + 1) % 50 == 0 or batch_number + 1 == len(test_generator):
            print(f"Predictions processed: {all_stats['samples']}/{len(test_images)}")

    if all_stats["samples"] != len(test_images):
        raise RuntimeError("Not all test images were processed.")

    global_results = summarized_metrics(all_stats)
    class_results = {
        k: summarized_metrics(stats)
        for k, stats in sorted(by_class.items())
    }

    print("\n=== IMAGE-WEIGHTED AND DATASET-WIDE RESULTS ===")
    for key in ("mean_image_iou", "mean_image_dice", "global_iou",
                "global_dice", "pixel_accuracy", "precision", "recall"):
        print(f"{key:>18}: {global_results[key]:.6f}")

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    with open(RESULTS_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "model_path": str(model_path),
            "model_name": model.name,
            "checkpoint_selection": "final exported SavedModel",
            "split": "test",
            "batch_size": BATCH_SIZE,
            "number_of_test_images": len(test_images),
            "threshold": THRESHOLD,
            "keras_metrics_matching_training": keras_results,
            "dataset_and_image_weighted_metrics": global_results,
            "per_class_folder": class_results,
        }, f, indent=2)

    with open(RESULTS_DIR / "test_overall_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "metric", "value"])
        for name, value in keras_results.items():
            writer.writerow(["keras_matching_training", name, value])
        for name, value in global_results.items():
            writer.writerow(["all_test_images", name, value])

    with open(RESULTS_DIR / "test_per_image_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "class_folder", "image_file", "iou", "dice",
            "true_lesion_pixels", "predicted_lesion_pixels"
        ])
        writer.writeheader()
        writer.writerows(per_image_rows)

    with open(RESULTS_DIR / "test_per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class_folder"] + list(global_results.keys()))
        writer.writeheader()
        for label, data in class_results.items():
            writer.writerow({"class_folder": label, **data})

    save_bar_plot(keras_results)

    print("\nEvaluation completed. Saved outputs to:", RESULTS_DIR)
    print("The 'keras' scores are directly comparable with your training log.")
    print("Global IoU/Dice combine all pixels; mean-image IoU/Dice weight images equally.")


if __name__ == "__main__":
    main()
