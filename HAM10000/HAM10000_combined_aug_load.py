
import os
import cv2
import numpy as np
from tensorflow.keras.utils import Sequence

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

train_directory = r"E:\HAM10000_seg\train"
val_directory = r"E:\HAM10000_seg\validation"
test_directory = r"E:\HAM10000_seg\test"

target_shape = (224, 224)
batch_size = 6
mask_threshold = 128

# --------------------------------------------------
# COLLECT IMAGE AND MASK PATHS
# --------------------------------------------------

def collect_image_mask_paths(directory):

    if not os.path.isdir(directory):
        raise FileNotFoundError(directory)

    image_paths = []
    mask_paths = []

    class_folders = sorted(
        folder for folder in os.listdir(directory)
        if os.path.isdir(os.path.join(directory, folder))
    )

    for class_folder in class_folders:

        images_folder = os.path.join(
            directory, class_folder, "Images"
        )

        masks_folder = os.path.join(
            directory, class_folder, "Masks"
        )

        if not os.path.isdir(images_folder):
            raise FileNotFoundError(images_folder)

        if not os.path.isdir(masks_folder):
            raise FileNotFoundError(masks_folder)

        image_files = sorted(
            file for file in os.listdir(images_folder)
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            )
        )

        mask_files = sorted(
            file for file in os.listdir(masks_folder)
            if file.lower().endswith(".png")
        )

        # Match images and masks using filenames
        mask_lookup = {}

        for mask_file in mask_files:

            stem = os.path.splitext(mask_file)[0].lower()

            for suffix in ("_segmentation", "_mask"):
                if stem.endswith(suffix):
                    stem = stem[:-len(suffix)]
                    break

            if stem in mask_lookup:
                raise ValueError(
                    f"Duplicate mask: {stem}"
                )

            mask_lookup[stem] = mask_file

        class_count = 0

        for image_file in image_files:

            image_stem = os.path.splitext(
                image_file
            )[0].lower()

            mask_file = mask_lookup.get(image_stem)

            if mask_file is None:
                raise FileNotFoundError(
                    f"No matching mask for {image_file}"
                )

            image_paths.append(
                os.path.join(images_folder, image_file)
            )

            mask_paths.append(
                os.path.join(masks_folder, mask_file)
            )

            class_count += 1

        print(
            f"{class_folder}: {class_count} image-mask pairs"
        )

    if not image_paths:
        raise ValueError("No image-mask pairs found.")

    return image_paths, mask_paths


# --------------------------------------------------
# MEMORY-EFFICIENT DATA GENERATOR
# --------------------------------------------------

class ImageMaskGenerator(Sequence):

    def __init__(
        self,
        image_paths,
        mask_paths,
        batch_size=6,
        target_shape=(224, 224),
        mask_threshold=128,
        shuffle=True
    ):

        if len(image_paths) != len(mask_paths):
            raise ValueError(
                "Number of images and masks must match."
            )

        if not image_paths:
            raise ValueError("Dataset is empty.")

        if batch_size < 1:
            raise ValueError("Invalid batch size.")

        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.batch_size = batch_size
        self.target_shape = target_shape
        self.mask_threshold = mask_threshold
        self.shuffle = shuffle

        self.indices = np.arange(
            len(self.image_paths)
        )

        self.on_epoch_end()

    def __len__(self):

        return (
            len(self.image_paths) + self.batch_size - 1
        ) // self.batch_size

    def __getitem__(self, index):

        if index < 0 or index >= len(self):
            raise IndexError("Batch index out of range.")

        start = index * self.batch_size
        end = min(
            start + self.batch_size,
            len(self.image_paths)
        )

        batch_indices = self.indices[start:end]

        height, width = self.target_shape

        X_batch = np.empty(
            (len(batch_indices), height, width, 3),
            dtype=np.float32
        )

        y_batch = np.empty(
            (len(batch_indices), height, width, 1),
            dtype=np.float32
        )

        for batch_pos, idx in enumerate(batch_indices):

            image_path = self.image_paths[idx]
            mask_path = self.mask_paths[idx]

            # Read RGB image and grayscale mask
            image = cv2.imread(
                image_path,
                cv2.IMREAD_COLOR
            )

            mask = cv2.imread(
                mask_path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None or mask is None:
                raise ValueError(
                    f"Failed to load:\n"
                    f"Image: {image_path}\n"
                    f"Mask: {mask_path}"
                )

            # --------------------------------------
            # RESIZE IMAGE
            # --------------------------------------

            image = cv2.resize(
                image,
                (width, height),
                interpolation=cv2.INTER_LINEAR
            )

            # Convert BGR to RGB
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            # Normalize image to [0, 1]
            image = image.astype(np.float32) / 255.0

            # --------------------------------------
            # RESIZE MASK
            # --------------------------------------

            mask = cv2.resize(
                mask,
                (width, height),
                interpolation=cv2.INTER_NEAREST
            )

            # --------------------------------------
            # CONVERT GRAYSCALE MASK TO BINARY
            # --------------------------------------

            # Already binary masks with values 0 and 1
            if mask.max() <= 1:
                mask = (mask > 0).astype(np.float32)

            # Grayscale masks with values 0 to 255
            else:
                mask = (
                    mask >= self.mask_threshold
                ).astype(np.float32)

            # Add channel dimension
            mask = np.expand_dims(mask, axis=-1)

            X_batch[batch_pos] = image
            y_batch[batch_pos] = mask

        return X_batch, y_batch

    def on_epoch_end(self):

        if self.shuffle:
            np.random.shuffle(self.indices)


# --------------------------------------------------
# LOAD TRAINING DATASET
# --------------------------------------------------

print("\nCollecting training dataset...")

train_images, train_masks = collect_image_mask_paths(
    train_directory
)

# --------------------------------------------------
# LOAD VALIDATION DATASET
# --------------------------------------------------

print("\nCollecting validation dataset...")

val_images, val_masks = collect_image_mask_paths(
    val_directory
)

# --------------------------------------------------
# LOAD TEST DATASET
# --------------------------------------------------

print("\nCollecting test dataset...")

test_images, test_masks = collect_image_mask_paths(
    test_directory
)

# --------------------------------------------------
# CREATE DATA GENERATORS
# --------------------------------------------------

train_generator = ImageMaskGenerator(
    train_images,
    train_masks,
    batch_size=batch_size,
    target_shape=target_shape,
    mask_threshold=mask_threshold,
    shuffle=True
)

val_generator = ImageMaskGenerator(
    val_images,
    val_masks,
    batch_size=batch_size,
    target_shape=target_shape,
    mask_threshold=mask_threshold,
    shuffle=False
)

test_generator = ImageMaskGenerator(
    test_images,
    test_masks,
    batch_size=batch_size,
    target_shape=target_shape,
    mask_threshold=mask_threshold,
    shuffle=False
)

# --------------------------------------------------
# PRINT DATASET SHAPES
# WITHOUT LOADING ENTIRE DATASET INTO RAM
# --------------------------------------------------

height, width = target_shape

print("\n----------------------------------")
print("DATASET SHAPES")
print("----------------------------------")

print(
    "Train Images shape:",
    (len(train_images), height, width, 3)
)

print(
    "Train Masks shape:",
    (len(train_masks), height, width, 1)
)

print(
    "Validation Images shape:",
    (len(val_images), height, width, 3)
)

print(
    "Validation Masks shape:",
    (len(val_masks), height, width, 1)
)

print(
    "Test Images shape:",
    (len(test_images), height, width, 3)
)

print(
    "Test Masks shape:",
    (len(test_masks), height, width, 1)
)

# --------------------------------------------------
# PRINT NUMBER OF BATCHES
# --------------------------------------------------

print("\n----------------------------------")
print("NUMBER OF BATCHES")
print("----------------------------------")

print("Training batches:", len(train_generator))
print("Validation batches:", len(val_generator))
print("Test batches:", len(test_generator))

# --------------------------------------------------
# TEST FIRST TRAINING BATCH
# --------------------------------------------------

print("\nTesting first training batch...")

X_train, y_train = train_generator[0]

print("X_train batch shape:", X_train.shape)
print("y_train batch shape:", y_train.shape)

print("Image dtype:", X_train.dtype)
print("Mask dtype:", y_train.dtype)

print(
    "Image pixel range:",
    X_train.min(),
    X_train.max()
)

print(
    "Mask unique values:",
    np.unique(y_train)
)

print("\nDataset loading successful.")

# --------------------------------------------------
# EXAMPLE: TRAIN MODEL USING GENERATORS
# --------------------------------------------------

# Your segmentation model must output
# (224, 224, 1) with sigmoid activation.

# history = model.fit(
#     train_generator,
#     validation_data=val_generator,
#     epochs=100
# )

# results = model.evaluate(test_generator)
