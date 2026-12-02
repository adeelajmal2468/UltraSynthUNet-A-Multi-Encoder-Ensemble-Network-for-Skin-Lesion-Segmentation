"""Evaluate the ISIC2018 DenseNet169 + U-Net, TensorFlow 2.10.

Default: validation-best H5 if present, otherwise final H5; all 1,000 test pairs, metrics at 224 x 224.
--final: explicitly choose final epoch instead (no selection by test results).
--native-resolution: additionally score probabilities resized back to each
original mask's dimensions. This uses the same 224 x 224 model inference.
No training, no modification of weights or datasets.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf

from ISIC2018_UNET_plus_DenseNet169 import binary_iou, dice_coefficient

WEIGHTS_DIR = Path(r"E:\ISIC2018_seg\Weights")
BEST_MODEL_PATH = WEIGHTS_DIR / "ISIC2018_DenseNet169_UNET_best.h5"
FINAL_MODEL_PATH = WEIGHTS_DIR / "ISIC2018_DenseNet169_UNET.h5"
THRESHOLD = 0.5
JACCARD_CUTOFF = 0.65
EPSILON = 1e-7
BATCH_SIZE = 2
NUM_PREVIEWS = 10


def safe_divide(n, d, empty_value=0.0):
    return float(n / d) if d else float(empty_value)


def make_empty_stats():
    return dict(samples=0, tp=0, fp=0, tn=0, fn=0,
                sum_iou=0.0, sum_dice=0.0, sum_thresholded_jaccard=0.0,
                below_threshold=0)


def accumulate(stats, true, pred):
    """Boolean arrays for one image; count pixels with int64-safe totals."""
    tp = int(np.count_nonzero(true & pred))
    fp = int(np.count_nonzero(~true & pred))
    fn = int(np.count_nonzero(true & ~pred))
    tn = int(true.size - tp - fp - fn)
    iou = (tp + EPSILON) / (tp + fp + fn + EPSILON)
    dice = (2 * tp + EPSILON) / (2 * tp + fp + fn + EPSILON)
    # Challenge cutoff uses un-smoothed Jaccard, to avoid epsilon moving
    # a value just below 0.65 over the cutoff.
    raw_iou = safe_divide(tp, tp + fp + fn, empty_value=1.0)
    tj = raw_iou if raw_iou >= JACCARD_CUTOFF else 0.0
    stats['samples'] += 1
    for name, value in [('tp', tp), ('fp', fp), ('tn', tn), ('fn', fn)]:
        stats[name] += value
    stats['sum_iou'] += iou
    stats['sum_dice'] += dice
    stats['sum_thresholded_jaccard'] += tj
    stats['below_threshold'] += int(raw_iou < JACCARD_CUTOFF)
    return dict(iou=iou, dice=dice, thresholded_jaccard=tj, tp=tp, fp=fp,
                tn=tn, fn=fn, true_lesion_pixels=tp+fn,
                predicted_lesion_pixels=tp+fp)


def summarized_metrics(stats):
    tp, fp, tn, fn = (stats[name] for name in ('tp', 'fp', 'tn', 'fn'))
    n = stats['samples']
    return dict(images=n, mean_image_iou=safe_divide(stats['sum_iou'], n),
                mean_image_dice=safe_divide(stats['sum_dice'], n),
                mean_thresholded_jaccard=safe_divide(stats['sum_thresholded_jaccard'], n),
                images_below_jaccard_cutoff=stats['below_threshold'],
                global_iou=safe_divide(tp, tp+fp+fn, 1.0),
                global_dice=safe_divide(2*tp, 2*tp+fp+fn, 1.0),
                pixel_accuracy=safe_divide(tp+tn, tp+fp+tn+fn),
                precision=safe_divide(tp, tp+fp), recall=safe_divide(tp, tp+fn),
                tp=tp, fp=fp, tn=tn, fn=fn)


def native_ground_truth(root, row, file_sha256):
    path = root / row['source_mask']
    if file_sha256(path) != row['source_mask_sha256']:
        raise ValueError(f"Original mask checksum differs: {path}")
    with Image.open(path) as im:
        if im.mode in ('RGB', 'RGBA', 'P'):
            rgb = np.asarray(im.convert('RGB'))
            if not (np.array_equal(rgb[...,0], rgb[...,1]) and np.array_equal(rgb[...,0], rgb[...,2])):
                raise ValueError(f"Non-grayscale mask: {path}")
            raw = rgb[...,0]
        else:
            raw = np.asarray(im)
    if raw.ndim != 2 or raw.shape != (int(row['source_height']), int(row['source_width'])):
        raise ValueError(f"Unexpected native mask dimensions: {path}")
    if not (np.all((raw == 0) | (raw == 1)) or np.all((raw == 0) | (raw == 255))):
        raise ValueError(f"Nonbinary native mask: {path}")
    return raw > 0


def save_example(directory, name, image, true, pred, prob, metrics):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    axes[0].imshow(image)
    axes[1].imshow(true, cmap='gray', vmin=0, vmax=1)
    axes[2].imshow(pred, cmap='gray', vmin=0, vmax=1)
    axes[3].imshow(prob, cmap='gray', vmin=0, vmax=1)
    for ax, title in zip(axes, ['Input', 'Ground truth', 'Prediction (>= 0.5)', 'Probability']):
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(f"{name} | Dice {metrics['dice']:.4f} | IoU {metrics['iou']:.4f}")
    fig.tight_layout()
    fig.savefig(directory / f"example_{name}.png", dpi=170)
    plt.close(fig)


def save_bar_plot(directory, metrics):
    keys = ['pixel_accuracy','mean_image_iou','mean_image_dice','precision','recall','mean_thresholded_jaccard']
    labels = ['Accuracy','IoU','Dice/F1','Precision','Recall','Thresholded\nJaccard']
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [metrics[k] for k in keys]
    bars = ax.bar(labels, values)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Score')
    ax.set_title('ISIC2018 DenseNet169 + U-Net test metrics (224 x 224)')
    for bar, value in zip(bars, values):
        ax.text(bar.get_x()+bar.get_width()/2, value+0.012, f'{value:.4f}', ha='center')
    fig.tight_layout()
    fig.savefig(directory / 'test_metrics.png', dpi=300)
    plt.close(fig)


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot export empty CSV.')
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true', help='Use final model, not validation-best.')
    parser.add_argument('--native-resolution', action='store_true', help='Also evaluate at original mask resolution.')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    print('TensorFlow version:', tf.__version__)
    for gpu in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except (RuntimeError, ValueError) as exc:
            print('GPU memory growth could not be set:', exc)

    from ISIC2018_combined_aug_load import (DATA_DIR, file_sha256,
                                           ImageMaskGenerator, test_images, test_masks)
    if len(test_images) != 1000 or len(test_masks) != 1000:
        raise ValueError('Expected all 1,000 official test pairs.')
    generator = ImageMaskGenerator(test_images, test_masks, batch_size=args.batch_size,
                                   target_shape=(224,224), mask_threshold=128, shuffle=False)
    if args.final:
        model_path = FINAL_MODEL_PATH
        selection = 'final'
    elif BEST_MODEL_PATH.is_file():
        model_path = BEST_MODEL_PATH
        selection = 'best_validation_loss'
    elif FINAL_MODEL_PATH.is_file():
        model_path = FINAL_MODEL_PATH
        selection = 'final'
        print('Validation-best model not found. Using final model instead:', model_path)
    else:
        raise FileNotFoundError(
            f"Neither validation-best nor final model found: {BEST_MODEL_PATH} or {FINAL_MODEL_PATH}."
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"Selected model not found: {model_path}.")

    manifest_hash = file_sha256(DATA_DIR / 'augmentation_manifest.csv')
    config_path = WEIGHTS_DIR / 'ISIC2018_DenseNet169_UNET_run_config.json'
    training_manifest_verified = False
    if config_path.is_file():
        with config_path.open(encoding='utf-8') as f:
            config = json.load(f)
        if config['dataset_manifest_sha256'] != manifest_hash:
            raise ValueError('Test dataset manifest differs from training run.')
        training_manifest_verified = True
    elif selection == 'final':
        print('WARNING: Training run configuration not found. '
              'Cannot verify dataset manifest against training run; evaluating final model anyway.')
    else:
        raise FileNotFoundError(f"Training run configuration not found: {config_path}.")

    best_state = None
    if selection == 'best_validation_loss':
        with (WEIGHTS_DIR / 'ISIC2018_DenseNet169_UNET_best_state.json').open(encoding='utf-8') as f:
            best_state = json.load(f)
    model_hash = file_sha256(model_path)
    if best_state is not None and best_state.get("model_sha256") != model_hash:
        raise ValueError("Validation-best checkpoint checksum differs from best state. Resume training to recover or inspect files.")
    print('Selected model:', model_path)
    model = tf.keras.models.load_model(str(model_path), compile=False)
    if (model.name != 'DenseNet169_Binary_UNet' or model.input_shape[1:] != (224,224,3)
            or model.output_shape[1:] != (224,224,1)):
        raise ValueError('Unexpected architecture or input/output shape.')
    model.compile(optimizer=tf.keras.optimizers.Adamax(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=[
                      tf.keras.metrics.BinaryAccuracy(name='binary_accuracy'),
                      binary_iou, dice_coefficient,
                      tf.keras.metrics.Precision(name='precision'),
                      tf.keras.metrics.Recall(name='recall')])
    directory = WEIGHTS_DIR / 'Test_Results' / f"{selection}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    directory.mkdir(parents=True, exist_ok=False)
    print(f'Evaluating {len(test_images):,} images in {len(generator):,} batches.')
    # Same compiled metrics as our HAM10000 test script. No gradient updates.
    keras_results = {k: float(v) for k,v in model.evaluate(generator, verbose=1, return_dict=True,
                           workers=1, use_multiprocessing=False, max_queue_size=2).items()}
    if not all(np.isfinite(v) for v in keras_results.values()):
        raise ValueError('Nonfinite compiled evaluation metric.')

    manifest = {}
    if args.native_resolution:
        with (DATA_DIR / 'augmentation_manifest.csv').open(newline='', encoding='utf-8') as f:
            manifest = {Path(r['image']).name: r for r in csv.DictReader(f) if r['split']=='test'}
        if len(manifest) != 1000:
            raise ValueError('Unexpected native test manifest count.')
    stats, native_stats = make_empty_stats(), make_empty_stats()
    rows, native_rows = [], []
    # Evenly spaced, predetermined examples; not selected by test performance.
    examples = set(np.linspace(0, len(test_images)-1, NUM_PREVIEWS, dtype=int))
    for b in range(len(generator)):
        x, y = generator[b]
        probabilities = np.asarray(model.predict_on_batch(x))
        if probabilities.shape != y.shape or not np.all(np.isfinite(probabilities)):
            raise ValueError('Invalid model predictions.')
        for j in range(len(x)):
            index = int(generator.indices[b*generator.batch_size+j])
            name = Path(test_images[index]).name
            true = y[j,...,0] >= THRESHOLD
            prob = probabilities[j,...,0]
            pred = prob >= THRESHOLD
            row = accumulate(stats, true, pred)
            rows.append(dict(image_file=name, **row))
            if index in examples:
                save_example(directory, Path(name).stem, x[j], true, pred, prob, row)
            if args.native_resolution:
                original = native_ground_truth(DATA_DIR.parent, manifest[name], file_sha256)
                height, width = original.shape
                native_pred = cv2.resize(prob, (width,height), interpolation=cv2.INTER_LINEAR) >= THRESHOLD
                native_rows.append(dict(image_file=name, width=width, height=height,
                                        **accumulate(native_stats, original, native_pred)))
                del original, native_pred
        if (b+1)%50 == 0 or b+1 == len(generator):
            print(f"Predictions processed: {stats['samples']:,}/1,000", flush=True)
    if stats['samples'] != 1000 or len({r['image_file'] for r in rows}) != 1000:
        raise RuntimeError('Not all test images evaluated exactly once.')
    if args.native_resolution and native_stats['samples'] != 1000:
        raise RuntimeError('Native resolution evaluation incomplete.')
    metrics = summarized_metrics(stats)
    results = dict(status='COMPLETE', model_path=str(model_path), model_sha256=model_hash,
                   model_selection=selection, best_state=best_state, dataset_manifest_sha256=manifest_hash,
                   training_manifest_verified=training_manifest_verified,
                   tensorflow_version=tf.__version__, threshold=THRESHOLD, jaccard_cutoff=JACCARD_CUTOFF,
                   number_of_test_images=1000, evaluation_resolution=[224,224],
                   keras_metrics_matching_training=keras_results, dataset_and_image_weighted_metrics=metrics)
    overall = [dict(scope=scope, metric=k, value=v) for scope, data in
               [('keras_matching_training', keras_results), ('all_test_images_224', metrics)] for k,v in data.items()]
    write_csv(directory / 'test_per_image_metrics.csv', rows)
    if args.native_resolution:
        native_metrics = summarized_metrics(native_stats)
        results['native_resolution_metrics'] = native_metrics
        results['native_resolution_method'] = 'Bilinear resize of 224x224 probabilities, threshold >=0.5, compare with original mask.'
        overall.extend(dict(scope='all_test_images_native', metric=k, value=v) for k,v in native_metrics.items())
        write_csv(directory / 'test_per_image_metrics_native.csv', native_rows)
    write_csv(directory / 'test_overall_metrics.csv', overall)
    save_bar_plot(directory, metrics)
    with (directory / 'test_metrics.json').open('w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print('\n=== KERAS METRICS (224 x 224) ===')
    for k,v in keras_results.items():
        print(f'{k:>30}: {v:.6f}')
    for label, data in [('IMAGE-WEIGHTED AND GLOBAL (224 x 224)',metrics)] + ([('NATIVE RESOLUTION',native_metrics)] if args.native_resolution else []):
        print('\n=== '+label+' ===')
        for k in ['pixel_accuracy','precision','recall','mean_image_dice','mean_image_iou','global_dice','global_iou','mean_thresholded_jaccard']:
            print(f'{k:>30}: {data[k]:.6f} ({data[k]*100:.2f}%)')
        print('Images with Jaccard below 0.65:',data['images_below_jaccard_cutoff'])
    print('\nEvaluation complete. Results:', directory)


if __name__ == '__main__':
    main()
