"""Offline ISIC2018 Task 1 preparation. Python 3.8+, no TensorFlow needed.

Default: 224x224, 11 augmented copies + original per training pair.
Validation/test: one resized copy only. Native inputs are never changed.
Run again with --resume after interruption; completed pairs are hash checked.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DATASET_ROOT = Path(r"E:\ISIC2018_seg")
IMAGE_SIZE = (224, 224)  # width, height
TOTAL_VERSIONS = 12  # includes the original (11 additional copies)
SEED = 42
JPEG_QUALITY = 95
MAX_ATTEMPTS = 50
SPLITS = {"train": ("Training", 2594), "validation": ("Validation", 100), "test": ("Test", 1000)}
ID_RE = re.compile(r"ISIC_\d{7}", re.IGNORECASE)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as handle:
        h = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_bytes(path, data):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        handle.write(data)
    os.replace(str(temp), str(path))


def atomic_json(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def index_folder(folder, is_mask):
    if not folder.is_dir():
        raise ValueError(f"Missing directory: {folder}")
    indexed = {}
    extensions = {".png"} if is_mask else {".jpg", ".jpeg"}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        stem = path.stem
        if is_mask:
            if not stem.lower().endswith("_segmentation"):
                raise ValueError(f"Unexpected mask filename: {path}")
            stem = stem[:-len("_segmentation")]
        if not ID_RE.fullmatch(stem):
            raise ValueError(f"Unexpected ISIC identifier: {path}")
        key = stem.upper()
        if key in indexed:
            raise ValueError(f"Duplicate ID {key}: {indexed[key]} and {path}")
        indexed[key] = path
    return indexed


def collect(root):
    result = {}
    seen = set()
    for split, (name, expected) in SPLITS.items():
        images = index_folder(root / f"ISIC2018_Task1-2_{name}_Input", False)
        masks = index_folder(root / f"ISIC2018_Task1_{name}_GroundTruth", True)
        if images.keys() != masks.keys():
            raise ValueError(f"{split}: missing masks {sorted(images.keys()-masks.keys())[:10]}, "
                             f"missing images {sorted(masks.keys()-images.keys())[:10]}")
        if len(images) != expected:
            raise ValueError(f"{split}: expected {expected} pairs, found {len(images)}")
        overlap = seen.intersection(images)
        if overlap:
            raise ValueError(f"Cross-split duplicate identifiers: {sorted(overlap)[:10]}")
        seen.update(images)
        result[split] = [(key, images[key], masks[key]) for key in sorted(images)]
    return result


def read_pair(image_bytes, mask_bytes, key, split):
    # No EXIF auto-rotation: preserve the native coordinate system of the mask.
    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = np.array(im.convert("RGB"))
    with Image.open(io.BytesIO(mask_bytes)) as im:
        if im.mode in ("RGB", "RGBA", "P"):
            raw = np.asarray(im.convert("RGB"))
            if not (np.array_equal(raw[:, :, 0], raw[:, :, 1]) and
                    np.array_equal(raw[:, :, 0], raw[:, :, 2])):
                raise ValueError(f"{key}: mask has non-grayscale channels")
            raw = raw[:, :, 0]
        else:
            raw = np.asarray(im)
    if raw.ndim != 2 or rgb.shape[:2] != raw.shape:
        raise ValueError(f"{key}: native image/mask dimensions differ or mask is not 2D")
    values = set(np.unique(raw).tolist())
    if not (values <= {0, 1} or values <= {0, 255}):
        raise ValueError(f"{key}: invalid binary mask values {sorted(values)[:20]}")
    mask = (raw > 0).astype(np.uint8) * 255
    height, width = mask.shape
    original_nonempty = bool(mask.any())
    original_full = bool(mask.all())
    if split == "train" and (not original_nonempty or original_full):
        raise ValueError(f"{key}: unexpected empty/full original training mask")
    rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
    if original_nonempty and not mask.any():
        raise ValueError(f"{key}: lesion disappeared during resize; inspect before proceeding")
    if split == "train" and mask.all():
        raise ValueError(f"{key}: training mask became full during resize; inspect before proceeding")
    return rgb, mask, width, height, original_full


def variant_seed(key, index):
    # Stable across process restarts; independent of dataset order or interruptions.
    return int.from_bytes(hashlib.sha256(f"{SEED}:{key}:{index}".encode()).digest()[:8], "big")


def augment(rgb, mask, seed):
    rng = np.random.default_rng(seed)
    h, w = mask.shape
    for attempt in range(1, MAX_ATTEMPTS + 1):
        angle = float(rng.uniform(-10, 10))
        dx = float(rng.uniform(-0.1, 0.1))
        dy = float(rng.uniform(-0.1, 0.1))
        zoom = float(rng.uniform(0.9, 1.1))
        flip = bool(rng.random() < 0.5)
        matrix = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, zoom)
        matrix[0, 2] += dx * w
        matrix[1, 2] += dy * h
        transformed_mask = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST,
                                          borderMode=cv2.BORDER_REPLICATE)
        if not transformed_mask.any() or transformed_mask.all():
            continue  # avoid an empty or full training mask created by augmentation
        transformed_rgb = cv2.warpAffine(rgb, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
        if flip:
            transformed_rgb = cv2.flip(transformed_rgb, 1)
            transformed_mask = cv2.flip(transformed_mask, 1)
        return transformed_rgb, transformed_mask, {
            "rotation_deg": angle, "shift_x_fraction": dx, "shift_y_fraction": dy,
            "zoom": zoom, "horizontal_flip": int(flip), "attempt": attempt,
        }
    raise ValueError("Could not generate a nonempty, nonfull training mask after retries")


def save_pair(out, split, stem, rgb, mask):
    image_rel = Path(split) / "Images" / (stem + ".jpg")
    mask_rel = Path(split) / "Masks" / (stem + "_segmentation.png")
    ib, mb = io.BytesIO(), io.BytesIO()
    Image.fromarray(rgb).save(ib, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    Image.fromarray(mask).save(mb, format="PNG")
    image_bytes, mask_bytes = ib.getvalue(), mb.getvalue()
    atomic_bytes(out / image_rel, image_bytes)
    atomic_bytes(out / mask_rel, mask_bytes)
    return {"image": image_rel.as_posix(), "mask": mask_rel.as_posix(),
            "image_sha256": digest(image_bytes), "mask_sha256": digest(mask_bytes),
            "foreground_fraction": float(np.count_nonzero(mask) / mask.size)}


def prepare(root, out, resume=False):
    root, out = root.resolve(), out.resolve()
    if out == root or out in root.parents:
        raise ValueError("Output cannot be the dataset root or an ancestor")
    pairs = collect(root)
    for items in pairs.values():
        for _, image, mask in items[:1]:
            for path in (image.parent, mask.parent):
                if out == path or out in path.parents or path in out.parents:
                    raise ValueError("Output must not overlap any native input folder")
    config = {"format_version": 1, "dataset_root": str(root), "size_wh": list(IMAGE_SIZE),
              "total_training_versions": TOTAL_VERSIONS, "seed": SEED, "jpeg_quality": JPEG_QUALITY,
              "rotation_deg": [-10, 10], "shift_fraction": [-0.1, 0.1], "zoom": [0.9, 1.1],
              "horizontal_flip_probability": 0.5, "border": "replicate", "zoom_type": "isotropic",
              "image_interpolation": "linear", "mask_interpolation": "nearest", "max_attempts": MAX_ATTEMPTS,
              "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "pillow": Image.__version__},
              "source_ids": {split: [key for key, _, _ in items] for split, items in pairs.items()}}
    config_path = out / "augmentation_config.json"
    if out.exists():
        if not resume:
            raise ValueError(f"Output already exists: {out}. Use --resume or choose a new --output.")
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing output configuration differs or is missing; choose a new output folder")
    else:
        out.mkdir(parents=True)
        atomic_json(config_path, config)
    for split in pairs:
        for kind in ("Images", "Masks"):
            (out / split / kind).mkdir(parents=True, exist_ok=True)
    # Prevent a stale completion report from being mistaken for a completed rerun.
    for name in ("augmentation_summary.json", "augmentation_manifest.csv"):
        (out / name).unlink(missing_ok=True)
    db = sqlite3.connect(str(out / "augmentation_progress.sqlite3"))
    try:
        db.execute("CREATE TABLE IF NOT EXISTS done (split TEXT, id TEXT, source_hashes TEXT, records TEXT, PRIMARY KEY(split,id))")
        db.commit()
        for split, items in pairs.items():
            print(f"\n{split.upper()}: {len(items):,} originals", flush=True)
            versions = TOTAL_VERSIONS if split == "train" else 1
            for count, (key, image, mask_path) in enumerate(items, 1):
                image_bytes, mask_bytes = image.read_bytes(), mask_path.read_bytes()
                source_hashes = json.dumps([digest(image_bytes), digest(mask_bytes)])
                previous = db.execute("SELECT source_hashes,records FROM done WHERE split=? AND id=?", (split, key)).fetchone()
                if previous and previous[0] != source_hashes:
                    raise ValueError(f"{split}/{key}: native source changed; use a new output directory")
                records = json.loads(previous[1]) if previous else []
                valid = len(records) == versions and all(
                    (out / row[kind]).is_file() and file_digest(out / row[kind]) == row[kind + "_sha256"]
                    for row in records for kind in ("image", "mask"))
                if not valid:
                    rgb, mask, width, height, full = read_pair(image_bytes, mask_bytes, key, split)
                    records = []
                    for index in range(versions):
                        seed = variant_seed(key, index) if index else ""
                        if index:
                            a, b, transform = augment(rgb, mask, seed)
                            stem = f"{key}_aug_{index:02d}"
                        else:
                            a, b, stem = rgb, mask, key
                            transform = {"rotation_deg": 0, "shift_x_fraction": 0, "shift_y_fraction": 0,
                                         "zoom": 1, "horizontal_flip": 0, "attempt": 0}
                        record = {"split": split, "source_id": key, "variant": index,
                                  "is_augmented": int(index > 0), "variant_seed": seed,
                                  "source_image": image.relative_to(root).as_posix(),
                                  "source_mask": mask_path.relative_to(root).as_posix(),
                                  "source_image_sha256": json.loads(source_hashes)[0],
                                  "source_mask_sha256": json.loads(source_hashes)[1],
                                  "source_width": width, "source_height": height, "source_full_mask": int(full),
                                  **transform, **save_pair(out, split, stem, a, b)}
                        records.append(record)
                    db.execute("INSERT OR REPLACE INTO done VALUES (?,?,?,?)", (split, key, source_hashes, json.dumps(records)))
                    db.commit()
                if count % 100 == 0 or count == len(items):
                    print(f"  {count:,}/{len(items):,} source pairs processed ({count*versions:,} output pairs)", flush=True)
        rows = []
        summary = {}
        for split, items in pairs.items():
            split_rows = []
            for key, _, _ in items:
                entry = db.execute("SELECT records FROM done WHERE split=? AND id=?", (split,key)).fetchone()
                split_rows.extend(json.loads(entry[0]))
            expected = len(items) * (TOTAL_VERSIONS if split == "train" else 1)
            if len(split_rows) != expected:
                raise ValueError(f"{split}: manifest count mismatch")
            for kind, folder in (("image", "Images"), ("mask", "Masks")):
                actual = {p.relative_to(out).as_posix() for p in (out / split / folder).iterdir() if p.is_file()}
                required = {row[kind] for row in split_rows}
                # Clean only our temporary artifacts left by interrupted atomic writes.
                for rel in actual - required:
                    if rel.endswith(".tmp") and rel[:-4] in required:
                        (out / rel).unlink()
                actual = {p.relative_to(out).as_posix() for p in (out / split / folder).iterdir() if p.is_file()}
                if actual != required or len(required) != expected:
                    raise ValueError(f"{split}/{folder}: unexpected or missing files: {sorted(actual ^ required)[:10]}")
            rows.extend(split_rows)
            summary[split] = {"original_pairs": len(items), "augmented_pairs": expected-len(items),
                              "images": expected, "masks": expected}
        manifest = out / "augmentation_manifest.csv"
        temp = manifest.with_suffix(".csv.tmp")
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(temp), str(manifest))
        atomic_json(out / "augmentation_summary.json", {"status": "COMPLETE", "splits": summary,
                    "total_pairs": len(rows), "manifest_sha256": file_digest(manifest)})
        print("\nPREPARATION COMPLETE", flush=True)
        for split, counts in summary.items():
            print(f"{split}: {counts['images']:,} images | {counts['masks']:,} masks")
        print(f"Manifest: {manifest}\nOutput: {out}")
        return summary
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output", type=Path, help="Default: ROOT/Dataset_Prepared")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed output pairs")
    args = parser.parse_args()
    try:
        prepare(args.root, args.output or args.root / "Dataset_Prepared", args.resume)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"\nERROR: {exc}\n")


if __name__ == "__main__":
    main()
