"""Read-only audit of ISIC2018 Task 1 segmentation data (Python 3.8+).

Run: python ISIC2018_Dataset_Verification.py
Optional: python ISIC2018_Dataset_Verification.py --root "E:\\ISIC2018_seg"
Requires Pillow and NumPy only; no TensorFlow or GPU is required.
Original images and masks are never modified. Reports are written separately.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

DATA_ROOT = Path(r"E:\ISIC2018_seg")
SPLITS = {
    "train": ("ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1_Training_GroundTruth", 2594),
    "validation": ("ISIC2018_Task1-2_Validation_Input", "ISIC2018_Task1_Validation_GroundTruth", 100),
    "test": ("ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth", 1000),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
MASK_EXTENSIONS = {".png"}
OTHER_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PAIR_FIELDS = ["split", "image_id", "image_path", "mask_path", "image_width", "image_height",
               "mask_width", "mask_height", "image_mode", "mask_mode", "image_format", "mask_format",
               "image_exif_orientation", "mask_exif_orientation", "dimensions_match", "mask_unique_values",
               "mask_min", "mask_max", "mask_encoding", "foreground_pixels", "foreground_percent",
               "image_file_sha256", "image_rgb_sha256", "status", "issue_codes"]
ISSUE_FIELDS = ["severity", "split", "image_id", "code", "detail"]
DUP_FIELDS = ["type", "group", "cross_split", "split", "image_id", "image_path"]


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def index_folder(folder, kind, split, add_issue):
    result = defaultdict(list)
    if not folder.is_dir():
        add_issue("ERROR", split, "", "MISSING_FOLDER", str(folder))
        return result
    extensions = IMAGE_EXTENSIONS if kind == "image" else MASK_EXTENSIONS
    for path in sorted(folder.iterdir(), key=lambda p: p.name.casefold()):
        if not path.is_file():
            if path.is_dir():
                add_issue("WARNING", split, "", "UNEXPECTED_SUBFOLDER", str(path))
            continue
        if path.suffix.lower() not in extensions:
            if path.suffix.lower() in OTHER_IMAGE_EXTENSIONS:
                add_issue("ERROR", split, "", "UNEXPECTED_EXTENSION", str(path))
            continue
        stem = path.stem
        if kind == "mask":
            if not stem.lower().endswith("_segmentation"):
                add_issue("ERROR", split, stem, "INVALID_MASK_NAME", str(path))
                continue
            stem = stem[:-len("_segmentation")]
        key = stem.casefold()
        if not (stem.upper().startswith("ISIC_") and stem[5:].isdigit()):
            add_issue("WARNING", split, stem, "UNEXPECTED_ID_FORMAT", str(path))
        result[key].append(path)
    return result


def inspect_image(path, row):
    with Image.open(path) as im:
        im.load()  # Decode pixels, rather than only reading the header.
        row.update(image_width=im.width, image_height=im.height, image_mode=im.mode,
                   image_format=im.format, image_exif_orientation=im.getexif().get(274, 1))
        rgb = im.convert("RGB")
        h = hashlib.sha256()
        h.update(f"{rgb.width}x{rgb.height}:RGB:".encode("ascii"))
        h.update(rgb.tobytes())
        row["image_rgb_sha256"] = h.hexdigest()
    row["image_file_sha256"] = sha256_file(path)


def inspect_mask(path, row):
    """Inspect native pixel values, without silently converting colored masks to grayscale."""
    with Image.open(path) as im:
        im.load()
        row.update(mask_width=im.width, mask_height=im.height, mask_mode=im.mode,
                   mask_format=im.format, mask_exif_orientation=im.getexif().get(274, 1))
        if im.mode == "1":
            arr = np.asarray(im, dtype=np.uint8)  # Boolean pixels become 0/1.
        elif im.mode in ("L", "I", "F") or im.mode.startswith("I;16"):
            arr = np.asarray(im)
        else:
            rgb = np.asarray(im.convert("RGB"))
            if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and
                    np.array_equal(rgb[:, :, 0], rgb[:, :, 2])):
                raise ValueError("Mask contains non-grayscale colors; cannot interpret as binary without an explicit mapping")
            if "A" in im.getbands() or "transparency" in im.info:
                alpha = np.asarray(im.convert("RGBA"))[:, :, 3]
                if np.any(alpha != 255):
                    raise ValueError("Mask contains transparency; foreground interpretation is ambiguous")
            arr = rgb[:, :, 0]
        if arr.ndim != 2 or arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError("Invalid mask array or non-finite pixel values")
        values = np.unique(arr)
        row["mask_unique_values"] = ";".join(str(v.item()) for v in values)
        row["mask_min"] = values[0].item()
        row["mask_max"] = values[-1].item()
        if np.isin(values, [0, 1]).all():
            encoding = "0/1"
            binary = arr > 0
        elif np.isin(values, [0, 255]).all():
            encoding = "0/255"
            binary = arr >= 128
        else:
            row["mask_encoding"] = "NON_BINARY"
            return values, None
        row["mask_encoding"] = encoding
        count = int(np.count_nonzero(binary))
        row["foreground_pixels"] = count
        row["foreground_percent"] = round(100.0 * count / arr.size, 6)
        return values, count


def dimension_summary(split, kind, sizes):
    if not sizes:
        return f"  {kind}: no readable files"
    widths = np.array([w for w, h in sizes], dtype=np.int64)
    heights = np.array([h for w, h in sizes], dtype=np.int64)
    return (f"  {kind}: {len(set(sizes))} distinct dimensions (width x height); "
            f"width min/median/max = {widths.min()}/{np.median(widths):g}/{widths.max()}; "
            f"height min/median/max = {heights.min()}/{np.median(heights):g}/{heights.max()}")


def audit(root, output):
    output.mkdir(parents=True, exist_ok=False)
    issues, pairs, duplicates = [], [], []
    id_groups, rgb_groups, file_groups = defaultdict(list), defaultdict(list), defaultdict(list)
    size_counts, mask_values = Counter(), Counter()
    stats = {}

    def add_issue(severity, split, image_id, code, detail):
        issues.append(dict(severity=severity, split=split, image_id=image_id, code=code, detail=str(detail)))

    for split, (image_dir, mask_dir, expected) in SPLITS.items():
        print(f"\nChecking {split.upper()} (expected {expected:,} pairs)...", flush=True)
        images = index_folder(root / image_dir, "image", split, add_issue)
        masks = index_folder(root / mask_dir, "mask", split, add_issue)
        ni, nm = sum(map(len, images.values())), sum(map(len, masks.values()))
        stats[split] = dict(expected_pairs=expected, indexed_images=ni, indexed_masks=nm,
                            unique_image_ids=len(images), unique_mask_ids=len(masks),
                            unambiguous_pairs=0, readable_pairs=0, matching_dimensions=0,
                            binary_masks=0, empty_masks=0, full_masks=0, clean_pairs=0)
        s = stats[split]
        for kind, count in (("images", ni), ("masks", nm)):
            if count != expected:
                add_issue("ERROR", split, "", "COUNT_MISMATCH", f"Expected {expected} {kind}, indexed {count}")
        keys = sorted(set(images) | set(masks))
        for idx, key in enumerate(keys, 1):
            ip, mp = images.get(key, []), masks.get(key, [])
            image_id = ip[0].stem if ip else mp[0].stem[:-len("_segmentation")]
            row = dict(split=split, image_id=image_id, image_path=";".join(map(str, ip)), mask_path=";".join(map(str, mp)))
            start = len(issues)
            def flag(severity, code, detail):
                add_issue(severity, split, image_id, code, detail)
            for path in ip:
                id_groups[key].append((split, image_id, str(path)))
            if not ip:
                flag("ERROR", "MISSING_IMAGE", "No image for mask")
            if not mp:
                flag("ERROR", "MISSING_MASK", "No mask for image")
            if len(ip) > 1:
                flag("ERROR", "DUPLICATE_IMAGE_ID", row["image_path"])
            if len(mp) > 1:
                flag("ERROR", "DUPLICATE_MASK_ID", row["mask_path"])
            image_ok = mask_ok = False
            if len(ip) == 1:
                try:
                    inspect_image(ip[0], row)
                    image_ok = True
                    size_counts[(split, "image", row["image_width"], row["image_height"])] += 1
                    entry = (split, image_id, str(ip[0]))
                    rgb_groups[row["image_rgb_sha256"]].append(entry)
                    file_groups[row["image_file_sha256"]].append(entry)
                    if row["image_format"] != "JPEG":
                        flag("WARNING", "IMAGE_FORMAT_MISMATCH", row["image_format"])
                    if row["image_mode"] != "RGB":
                        flag("WARNING", "NON_RGB_IMAGE", row["image_mode"])
                    if row["image_exif_orientation"] != 1:
                        flag("WARNING", "IMAGE_EXIF_ORIENTATION", row["image_exif_orientation"])
                except Exception as exc:
                    flag("ERROR", "IMAGE_READ_ERROR", repr(exc))
            if len(mp) == 1:
                try:
                    values, foreground = inspect_mask(mp[0], row)
                    mask_ok = True
                    size_counts[(split, "mask", row["mask_width"], row["mask_height"])] += 1
                    for v in values:
                        mask_values[(split, str(v.item()))] += 1
                    if row["mask_format"] != "PNG":
                        flag("WARNING", "MASK_FORMAT_MISMATCH", row["mask_format"])
                    if row["mask_mode"] not in ("1", "L"):
                        flag("WARNING", "NON_STANDARD_MASK_MODE", row["mask_mode"])
                    if row["mask_exif_orientation"] != 1:
                        flag("WARNING", "MASK_EXIF_ORIENTATION", row["mask_exif_orientation"])
                    if foreground is None:
                        flag("ERROR", "NON_BINARY_MASK", f"{len(values)} distinct values; range {values[0]} to {values[-1]}")
                    else:
                        s["binary_masks"] += 1
                        if foreground == 0:
                            s["empty_masks"] += 1
                            flag("WARNING", "EMPTY_MASK", "No foreground pixels")
                        elif foreground == row["mask_width"] * row["mask_height"]:
                            s["full_masks"] += 1
                            flag("WARNING", "FULL_MASK", "All pixels are foreground")
                except Exception as exc:
                    flag("ERROR", "MASK_READ_OR_CONTENT_ERROR", repr(exc))
            if len(ip) == len(mp) == 1:
                s["unambiguous_pairs"] += 1
                if image_ok and mask_ok:
                    s["readable_pairs"] += 1
                    match = (row["image_width"], row["image_height"]) == (row["mask_width"], row["mask_height"])
                    row["dimensions_match"] = match
                    if match:
                        s["matching_dimensions"] += 1
                    else:
                        flag("ERROR", "DIMENSION_MISMATCH", f"Image {row['image_width']}x{row['image_height']}; mask {row['mask_width']}x{row['mask_height']}")
            local = issues[start:]
            row["status"] = "ERROR" if any(i["severity"] == "ERROR" for i in local) else "WARNING" if local else "OK"
            row["issue_codes"] = ";".join(i["code"] for i in local)
            pairs.append(row)
            if idx % 100 == 0 or idx == len(keys):
                print(f"  {idx:,}/{len(keys):,} IDs checked", flush=True)

    # Duplicate ID checks are case insensitive. Exact decoded RGB hashes catch
    # identical pixel arrays even if metadata differs. They do not catch near duplicates.
    for kind, groups in (("IMAGE_ID", id_groups), ("FILE_SHA256", file_groups), ("RGB_SHA256", rgb_groups)):
        for key, entries in sorted(groups.items()):
            if len(entries) < 2:
                continue
            cross = len({e[0] for e in entries}) > 1
            for split, image_id, path in entries:
                duplicates.append(dict(type=kind, group=key, cross_split=cross, split=split, image_id=image_id, image_path=path))
                # Local repeated IDs were already flagged above.
                if cross or kind != "IMAGE_ID":
                    add_issue("ERROR" if cross else "WARNING", split, image_id,
                              ("CROSS_SPLIT_" if cross else "WITHIN_SPLIT_") + kind,
                              f"{len(entries)} files in duplicate group; splits: {', '.join(sorted({e[0] for e in entries}))}")
    # Propagate all ID-level findings into per-pair report, including duplicate checks.
    by_id = defaultdict(list)
    for issue in issues:
        if issue["image_id"]:
            by_id[(issue["split"], issue["image_id"].casefold())].append(issue)
    for row in pairs:
        found = by_id[(row["split"], row["image_id"].casefold())]
        row["status"] = "ERROR" if any(i["severity"] == "ERROR" for i in found) else "WARNING" if found else "OK"
        row["issue_codes"] = ";".join(sorted({i["code"] for i in found}))
        if row["status"] == "OK":
            stats[row["split"]]["clean_pairs"] += 1

    write_csv(output / "pair_details.csv", PAIR_FIELDS, pairs)
    write_csv(output / "issues.csv", ISSUE_FIELDS, issues)
    write_csv(output / "duplicates.csv", DUP_FIELDS, duplicates)
    write_csv(output / "dimension_distribution.csv", ["split", "kind", "width", "height", "count"],
              [dict(split=s, kind=k, width=w, height=h, count=n) for (s, k, w, h), n in sorted(size_counts.items())])
    write_csv(output / "mask_value_distribution.csv", ["split", "pixel_value", "masks_containing_value"],
              [dict(split=s, pixel_value=v, masks_containing_value=n) for (s, v), n in sorted(mask_values.items())])
    severity = Counter(i["severity"] for i in issues)
    duplicate_groups = {(r["type"], r["group"]) for r in duplicates if r["cross_split"]}
    status = "FAIL" if severity["ERROR"] else "PASS WITH WARNINGS" if severity["WARNING"] else "PASS"
    lines = ["ISIC2018 DATASET VERIFICATION", f"Dataset root: {root}", f"Status: {status}",
             f"Expected total pairs: {sum(s[2] for s in SPLITS.values()):,}",
             f"Errors: {severity['ERROR']:,} | Warnings: {severity['WARNING']:,}",
             f"Cross-split duplicate groups (by check type, may overlap): {len(duplicate_groups)}"]
    for split, s in stats.items():
        lines += ["", split.upper()] + [f"  {k.replace('_', ' ')}: {v:,}" for k, v in s.items()]
        for kind in ("image", "mask"):
            sizes = [(w, h) for (sp, k, w, h), n in size_counts.items() if sp == split and k == kind for _ in range(n)]
            lines.append(dimension_summary(split, kind, sizes))
    lines += ["", "ISSUE COUNTS"] + [f"  {sev} {code}: {n:,}" for (sev, code), n in sorted(Counter((i['severity'], i['code']) for i in issues).items())]
    lines += ["", "Notes:", "- No original files were modified, resized, augmented or deleted.",
              "- Both 0/1 and 0/255 masks are accepted; other encodings need review.",
              "- Empty and full masks are warnings, not automatic exclusions.",
              "- Exact ID and content checks do not establish patient/lesion independence or detect near duplicates.",
              "- Matching dimensions do not prove visual mask alignment or clinical annotation accuracy.",
              "- Duplicate checks are within ISIC2018 only, not against HAM10000.",
              "- Counts are issue occurrences, not necessarily distinct affected files.", f"Reports: {output}"]
    report = "\n".join(lines) + "\n"
    (output / "verification_summary.txt").write_text(report, encoding="utf-8")
    (output / "verification_summary.json").write_text(json.dumps(dict(status=status, root=str(root), splits=stats,
        errors=severity["ERROR"], warnings=severity["WARNING"], cross_split_duplicate_groups=len(duplicate_groups),
        issue_counts=dict(Counter(i["code"] for i in issues))), indent=2), encoding="utf-8")
    print("\n" + report, flush=True)
    return 1 if severity["ERROR"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT, help="Original ISIC2018 dataset root")
    parser.add_argument("--output", type=Path, default=None, help="Parent directory for timestamped reports")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Dataset root not found: {args.root}")
    parent = args.output or args.root / "Dataset_Verification_Results"
    # A new report directory for each run prevents overwriting earlier audit results.
    output = parent / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    return audit(args.root, output)


if __name__ == "__main__":
    raise SystemExit(main())
