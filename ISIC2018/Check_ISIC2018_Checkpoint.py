
import os

# Use CPU for checkpoint inspection.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import h5py
import gc
import tensorflow as tf
from pathlib import Path

from ISIC2018_UNET_model import binary_iou, dice_coefficient

RESULTS_DIR = Path(r"E:\ISIC2018_seg\Weights")

CUSTOM_OBJECTS = {
    "binary_iou": binary_iou,
    "dice_coefficient": dice_coefficient,
}

BATCHES_PER_EPOCH = 5188

print("TensorFlow version:", tf.__version__)

for epoch in [58, 57]:

    path = RESULTS_DIR / f"ISIC2018_UNET_epoch_{epoch:04d}.h5"

    print("\n" + "=" * 65)
    print("CHECKPOINT:", path.name)
    print("Expected iterations:", epoch * BATCHES_PER_EPOCH)

    if not path.exists():
        print("Checkpoint not found.")
        continue

    # Inspect optimizer information stored directly in H5.
    print("\n--- H5 FILE CONTENTS ---")

    with h5py.File(path, "r") as f:

        print("Root groups:", list(f.keys()))

        if "optimizer_weights" in f:

            group = f["optimizer_weights"]

            def inspect_variable(name, obj):
                if isinstance(obj, h5py.Dataset):
                    if obj.shape == ():
                        print(
                            "Stored scalar:",
                            name,
                            "=",
                            obj[()]
                        )

            group.visititems(inspect_variable)

        else:
            print("Optimizer weights are missing from H5.")

    # Load the model normally.
    print("\n--- TENSORFLOW RESTORATION ---")

    model = None

    try:
        model = tf.keras.models.load_model(
            str(path),
            custom_objects=CUSTOM_OBJECTS,
            compile=True
        )

        print("Model name:", model.name)
        print("Optimizer:", type(model.optimizer).__name__)

        print(
            "Restored optimizer iterations:",
            int(model.optimizer.iterations.numpy())
        )

        print(
            "Optimizer variables:",
            len(model.optimizer.variables())
        )

        print(
            "Expected minimum optimizer variables:",
            2 * len(model.trainable_weights) + 1
        )

        print("Model parameters:", model.count_params())
        print("Input shape:", model.input_shape)
        print("Output shape:", model.output_shape)

    except Exception as exc:
        print("Loading error:", exc)

    finally:
        del model
        tf.keras.backend.clear_session()
        gc.collect()

print("\nCheckpoint inspection completed.")
