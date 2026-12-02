"""Memory-efficient ISIC2018 binary segmentation loader (TensorFlow 2.10).

Run directly for a first/last-batch smoke test:
    python ISIC2018_combined_aug_load.py
Run a complete, sequential decode and checksum audit (optional):
    python ISIC2018_combined_aug_load.py --full-check

Import ImageMaskGenerator and the *_images / *_masks path lists from training
scripts. No images are decoded at import time. The dataset is never modified.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.utils import Sequence

DATA_DIR = Path(r"E:\ISIC2018_seg\Dataset_Prepared")
train_directory = str(DATA_DIR / "train")
val_directory = str(DATA_DIR / "validation")
test_directory = str(DATA_DIR / "test")
target_shape = (224, 224)  # height, width
batch_size = 6
test_batch_size = 2
mask_threshold = 128
EXPECTED_ORIGINALS = {"train": 2594, "validation": 100, "test": 1000}
TOTAL_TRAIN_VERSIONS = 12


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def collect_image_mask_paths(directory):
    """Match flat Images/Masks directories, including augmented suffixes."""
    directory = Path(directory)
    images_dir, masks_dir = directory / "Images", directory / "Masks"
    for folder in (images_dir, masks_dir):
        if not folder.is_dir():
            raise FileNotFoundError(str(folder))
    images, masks = {}, {}
    for folder, lookup, suffix in ((images_dir, images, ".jpg"),
                                   (masks_dir, masks, ".png")):
        for path in folder.iterdir():
            if not path.is_file():
                raise ValueError(f"Unexpected subdirectory: {path}")
            if path.suffix.lower() != suffix:
                raise ValueError(f"Unexpected file in prepared dataset: {path}")
            key = path.stem.lower()
            if folder == masks_dir:
                if not key.endswith("_segmentation"):
                    raise ValueError(f"Invalid mask name: {path}")
                key = key[:-len("_segmentation")]
            if key in lookup:
                raise ValueError(f"Duplicate ID: {key} in {folder}")
            lookup[key] = str(path)
    missing_masks = sorted(images.keys() - masks.keys())
    missing_images = sorted(masks.keys() - images.keys())
    if missing_masks or missing_images:
        raise ValueError(f"{directory}: missing masks {missing_masks[:10]}; "
                         f"missing images {missing_images[:10]}")
    if not images:
        raise ValueError(f"No image-mask pairs in {directory}")
    keys = sorted(images)
    return [images[k] for k in keys], [masks[k] for k in keys]


def index_dataset(root, expected_originals=None, versions=TOTAL_TRAIN_VERSIONS):
    """Validate the completion summary, manifest and on-disk filename sets.

    This checks the manifest's checksum, not each image's checksum. Use the
    optional full audit for a sequential check of every file's contents.
    """
    root = Path(root)
    expected_originals = EXPECTED_ORIGINALS if expected_originals is None else expected_originals
    summary_path = root / "augmentation_summary.json"
    manifest_path = root / "augmentation_manifest.csv"
    with summary_path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if summary.get("status") != "COMPLETE":
        raise ValueError("Augmentation summary is not COMPLETE. Finish augmentation first.")
    if file_sha256(manifest_path) != summary.get("manifest_sha256"):
        raise ValueError("Augmentation manifest checksum differs from summary.")
    data, expected_paths = {}, {}
    for split, originals in expected_originals.items():
        count = originals * (versions if split == "train" else 1)
        actual = summary["splits"][split]
        expected = dict(images=count, masks=count, original_pairs=originals,
                        augmented_pairs=count-originals)
        if any(actual.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Unexpected summary counts for {split}: {actual}")
        image_paths, mask_paths = collect_image_mask_paths(root / split)
        if len(image_paths) != count:
            raise ValueError(f"{split}: expected {count:,} pairs, found {len(image_paths):,}")
        data[split] = (image_paths, mask_paths)
        expected_paths[split] = {(Path(i).relative_to(root).as_posix(),
                                  Path(m).relative_to(root).as_posix())
                                 for i, m in zip(image_paths, mask_paths)}
    if summary.get("total_pairs") != sum(len(p[0]) for p in data.values()):
        raise ValueError("Summary total pair count differs from dataset.")
    seen = {s: set() for s in data}
    source_variants = {s: {} for s in data}
    source_split = {}
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            split, source, variant = row["split"], row["source_id"], int(row["variant"])
            if split not in data:
                raise ValueError(f"Unknown manifest split: {split}")
            if not source or Path(source).name != source:
                raise ValueError(f"Invalid source ID: {source}")
            allowed = versions if split == "train" else 1
            if not 0 <= variant < allowed or int(row["is_augmented"]) != int(variant > 0):
                raise ValueError(f"Invalid augmentation variant: {split}/{source}/{variant}")
            if source_split.setdefault(source.lower(), split) != split:
                raise ValueError(f"Source ID appears across partitions: {source}")
            stem = source if variant == 0 else f"{source}_aug_{variant:02d}"
            pair = (row["image"], row["mask"])
            expected_pair = (f"{split}/Images/{stem}.jpg", f"{split}/Masks/{stem}_segmentation.png")
            if pair != expected_pair or pair not in expected_paths[split] or pair in seen[split]:
                raise ValueError(f"Unexpected or duplicate manifest pair: {pair}")
            seen[split].add(pair)
            source_variants[split].setdefault(source, set()).add(variant)
    for split in data:
        required = set(range(versions if split == "train" else 1))
        if seen[split] != expected_paths[split]:
            raise ValueError(f"{split}: manifest and folder contents differ")
        if (len(source_variants[split]) != expected_originals[split] or
                any(v != required for v in source_variants[split].values())):
            raise ValueError(f"{split}: original or augmented variants missing")
    return data


class ImageMaskGenerator(Sequence):
    """Read only one batch; maintain image-mask pairing and partial batches."""

    def __init__(self, image_paths, mask_paths, batch_size=6,
                 target_shape=(224, 224), mask_threshold=128, shuffle=True):
        super().__init__()
        if len(image_paths) != len(mask_paths) or len(image_paths) == 0:
            raise ValueError("Nonempty, equally sized image and mask path lists required.")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("Invalid batch size.")
        if len(target_shape) != 2 or any(not isinstance(v, (int, np.integer)) or v < 1 for v in target_shape):
            raise ValueError("target_shape must contain positive integer height and width.")
        if not 1 <= mask_threshold <= 255:
            raise ValueError("Invalid mask threshold.")
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.batch_size = int(batch_size)
        self.target_shape = tuple(target_shape)
        self.mask_threshold = mask_threshold
        self.shuffle = shuffle
        self.indices = np.arange(len(self.image_paths))
        self.on_epoch_end()

    def __len__(self):
        return (len(self.image_paths) + self.batch_size - 1) // self.batch_size

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError("Batch index out of range.")
        indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]
        height, width = self.target_shape
        x = np.empty((len(indices), height, width, 3), dtype=np.float32)
        y = np.empty((len(indices), height, width, 1), dtype=np.float32)
        for pos, idx in enumerate(indices):
            image_path, mask_path = self.image_paths[idx], self.mask_paths[idx]
            image = cv2.imread(image_path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if image is None or mask is None:
                raise ValueError(f"Failed to read image or mask: {image_path} / {mask_path}")
            if mask.ndim != 2 or mask.dtype != np.uint8:
                raise ValueError(f"Expected a single-channel uint8 PNG: {mask_path}")
            if image.shape[:2] != mask.shape:
                raise ValueError(f"Image-mask dimension mismatch: {image_path} / {mask_path}")
            # Prepared masks should be binary. Reject unexpected grayscale values
            # rather than silently hide a damaged or incorrectly prepared mask.
            maximum = int(mask.max())
            if maximum > 1 and np.any((mask != 0) & (mask != 255)):
                raise ValueError(f"Nonbinary mask in prepared dataset: {mask_path}")
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            x[pos] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            y[pos, :, :, 0] = (mask > 0) if maximum <= 1 else (mask >= self.mask_threshold)
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)


def full_check(root):
    """Optional constant-memory check of all manifest checksums and pixels."""
    root = Path(root)
    count = 0
    with (root / "augmentation_manifest.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            image, mask = str(root / row["image"]), str(root / row["mask"])
            for key, path in (("image", image), ("mask", mask)):
                if file_sha256(path) != row[key + "_sha256"]:
                    raise ValueError(f"File checksum mismatch: {path}")
            im = cv2.imread(image, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            ma = cv2.imread(mask, cv2.IMREAD_UNCHANGED)
            if im is None or ma is None or im.shape != (*target_shape, 3) or ma.shape != target_shape:
                raise ValueError(f"Invalid prepared image or mask dimensions: {image} / {mask}")
            if ma.dtype != np.uint8 or np.any((ma != 0) & (ma != 255)):
                raise ValueError(f"Invalid prepared binary mask: {mask}")
            if row["split"] == "train" and (not ma.any() or ma.all()):
                raise ValueError(f"Empty or full training mask: {mask}")
            count += 1
            if count % 1000 == 0:
                print(f"  {count:,} pairs checked", flush=True)
    print(f"Full audit passed: {count:,} pairs.")


# Index filenames on import, but do not decode any images or build full arrays.
_dataset = index_dataset(DATA_DIR)
train_images, train_masks = _dataset["train"]
val_images, val_masks = _dataset["validation"]
test_images, test_masks = _dataset["test"]
train_generator = ImageMaskGenerator(train_images, train_masks, batch_size=batch_size,
                                     target_shape=target_shape, mask_threshold=mask_threshold, shuffle=True)
val_generator = ImageMaskGenerator(val_images, val_masks, batch_size=batch_size,
                                   target_shape=target_shape, mask_threshold=mask_threshold, shuffle=False)
test_generator = ImageMaskGenerator(test_images, test_masks, batch_size=test_batch_size,
                                    target_shape=target_shape, mask_threshold=mask_threshold, shuffle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-check", action="store_true", help="Audit all file checksums and decoded pixels.")
    args = parser.parse_args()
    print("\nISIC2018 DATASET LOADER")
    print(f"Dataset: {DATA_DIR}")
    print("Manifest, source variants and file counts: PASS")
    print("Logical dataset shapes (not allocated in RAM):")
    for name, generator in (("Train", train_generator), ("Validation", val_generator), ("Test", test_generator)):
        count = len(generator.image_paths)
        print(f"\n{name}: {count:,} pairs")
        print(f"  Images: {(count, *target_shape, 3)}")
        print(f"  Masks:  {(count, *target_shape, 1)}")
        print(f"  Batch size: {generator.batch_size}; batches: {len(generator):,}; shuffle: {generator.shuffle}")
        for label, i in (("First", 0), ("Last", len(generator)-1)):
            x, y = generator[i]
            assert x.dtype == y.dtype == np.float32
            assert np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 1
            assert np.isin(y, (0, 1)).all()
            print(f"  {label} batch: images {x.shape}, masks {y.shape}")
            print(f"    RGB range [{x.min():.4f}, {x.max():.4f}]; mask values {np.unique(y)}; dtype float32")
    if args.full_check:
        full_check(DATA_DIR)
    print("\nDataset loading successful.")


if __name__ == "__main__":
    main()
