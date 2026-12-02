"""Evaluate joint fine-tuned UltraSynthUNet from native TensorFlow checkpoints.
Default: final epoch; --best selects validation-best. No training occurs.
The five original H5 models and source manifest are required to rebuild the
architecture before restoring the JOINT checkpoint. All five sets of restored
weights reside in memory, but inference executes one branch at a time.
Use --cpu if GPU memory is insufficient. Requires TensorFlow 2.10.
"""
import argparse
import csv
import gc
import json
from datetime import datetime
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf
from ISIC2018_UNET_model import binary_iou, dice_coefficient
from ISIC2018_UNET_MultiEnsemble_Joint_model import (
    RESULTS_DIR, IMAGE_SIZE, MASK_THRESHOLD, BRANCHES, CHECKPOINT_DIR,
    BEST_CHECKPOINT_DIR, RUN_CONFIG, FINAL_STATE, read_json, select_sources,
    build_joint_ensemble, make_checkpoint, restore_checkpoint, configure_gpu,
    atomic_write_json,
)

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
    ax.set_title('ISIC2018 UltraSynthUNet fixed average (224 x 224)')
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


def evaluate_average(average, generator, directory, args, DATA_DIR, file_sha256):
    """Apply the exact shared Keras metrics and individual-test pixel statistics."""
    n = len(generator.image_paths)
    manifest = {}
    if args.native_resolution:
        with (DATA_DIR / 'augmentation_manifest.csv').open(newline='', encoding='utf-8') as f:
            manifest = {Path(r['image']).name: r for r in csv.DictReader(f)
                        if r['split'] == args.split}
        if len(manifest) != n:
            raise ValueError('Unexpected native-resolution manifest count.')
    stats, native_stats = make_empty_stats(), make_empty_stats()
    rows, native_rows = [], []
    examples = set(np.linspace(0, n-1, min(NUM_PREVIEWS, n), dtype=int))

    # Evaluate the cached probabilities with a weightless identity model.
    # test_on_batch accumulates Keras loss and metrics without running any
    # encoder again, or allocating a five-branch model. CPU avoids extra VRAM.
    with tf.device('/CPU:0'):
        inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 1), name='mean_probability_input')
        outputs = tf.keras.layers.Activation('linear')(inputs)
        evaluator = tf.keras.Model(inputs, outputs, name='probability_metric_evaluator')
        evaluator.compile(optimizer=tf.keras.optimizers.Adamax(learning_rate=0.001),
                          loss='binary_crossentropy', metrics=[
                              tf.keras.metrics.BinaryAccuracy(name='binary_accuracy'),
                              binary_iou, dice_coefficient,
                              tf.keras.metrics.Precision(name='precision'),
                              tf.keras.metrics.Recall(name='recall')])
        evaluator.reset_metrics()
        for b in range(len(generator)):
            x, y = generator[b]
            start = b * generator.batch_size
            probabilities = np.array(average[start:start+len(x)], dtype=np.float32, copy=True)
            if probabilities.shape != y.shape or not np.all(np.isfinite(probabilities)):
                raise ValueError('Invalid averaged probabilities.')
            keras_results = {k: float(v) for k, v in evaluator.test_on_batch(
                probabilities, y, reset_metrics=False, return_dict=True).items()}
            for j in range(len(x)):
                index = int(generator.indices[start+j])
                name = Path(generator.image_paths[index]).name
                true = y[j, ..., 0] >= THRESHOLD
                prob = probabilities[j, ..., 0]
                pred = prob >= THRESHOLD
                row = accumulate(stats, true, pred)
                rows.append(dict(image_file=name, **row))
                if index in examples:
                    save_example(directory, Path(name).stem, x[j], true, pred, prob, row)
                if args.native_resolution:
                    original = native_ground_truth(DATA_DIR.parent, manifest[name], file_sha256)
                    height, width = original.shape
                    native_pred = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR) >= THRESHOLD
                    native_rows.append(dict(image_file=name, width=width, height=height,
                                            **accumulate(native_stats, original, native_pred)))
                    del original, native_pred
            if (b+1) % 50 == 0 or b+1 == len(generator):
                print(f'Ensemble evaluated: {stats["samples"]:,}/{n:,}', flush=True)
    if not all(np.isfinite(v) for v in keras_results.values()):
        raise ValueError('Nonfinite compiled evaluation metric.')
    if stats['samples'] != n or len({r['image_file'] for r in rows}) != n:
        raise RuntimeError('Not all images evaluated exactly once.')
    if args.native_resolution and native_stats['samples'] != n:
        raise RuntimeError('Native resolution evaluation incomplete.')
    metrics = summarized_metrics(stats)
    overall = [dict(scope=scope, metric=k, value=v) for scope, data in
               [('keras_matching_training', keras_results), (f'all_{args.split}_images_224', metrics)]
               for k, v in data.items()]
    write_csv(directory / 'test_per_image_metrics.csv', rows)
    native_metrics = None
    if args.native_resolution:
        native_metrics = summarized_metrics(native_stats)
        overall.extend(dict(scope=f'all_{args.split}_images_native', metric=k, value=v)
                       for k, v in native_metrics.items())
        write_csv(directory / 'test_per_image_metrics_native.csv', native_rows)
    write_csv(directory / 'test_overall_metrics.csv', overall)
    save_bar_plot(directory, metrics)
    print('\n=== KERAS METRICS (224 x 224) ===')
    for k, v in keras_results.items():
        print(f'{k:>30}: {v:.6f}')
    for label, data in [('IMAGE-WEIGHTED AND GLOBAL (224 x 224)', metrics)] + (
            [('NATIVE RESOLUTION', native_metrics)] if args.native_resolution else []):
        print('\n=== ' + label + ' ===')
        for k in ['pixel_accuracy', 'precision', 'recall', 'mean_image_dice', 'mean_image_iou',
                  'global_dice', 'global_iou', 'mean_thresholded_jaccard']:
            print(f'{k:>30}: {data[k]:.6f} ({data[k]*100:.2f}%)')
        print('Images with Jaccard below 0.65:', data['images_below_jaccard_cutoff'])
    return keras_results, metrics, native_metrics


def checkpoint_files(prefix):
    path = Path(prefix)
    files = [Path(str(path) + '.index')] + sorted(path.parent.glob(path.name + '.data-*'))
    if not files[0].is_file() or len(files) < 2:
        raise FileNotFoundError(f'Incomplete TensorFlow checkpoint: {prefix}')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--final', action='store_true', help='Use completed final model (default).')
    selection.add_argument('--best', action='store_true', help='Use validation-best checkpoint.')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--cpu', action='store_true', help='Restore and infer on CPU to avoid GPU memory exhaustion.')
    parser.add_argument('--native-resolution', action='store_true')
    parser.add_argument('--keep-probabilities', action='store_true')
    args = parser.parse_args()
    args.split = 'test'
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    configure_gpu(args.cpu)
    from ISIC2018_combined_aug_load import (DATA_DIR, file_sha256, ImageMaskGenerator,
                                           test_images, test_masks)
    if len(test_images) != 1000 or len(test_masks) != 1000:
        raise ValueError('Expected 1,000 official test pairs.')
    manifest_hash = file_sha256(DATA_DIR / 'augmentation_manifest.csv')
    config = read_json(RUN_CONFIG)
    if config['dataset_manifest_sha256'] != manifest_hash:
        raise ValueError('Prepared dataset manifest differs from joint training.')
    sources = select_sources(manifest_hash, file_sha256, require_existing=True)
    if args.best:
        prefix = tf.train.latest_checkpoint(str(BEST_CHECKPOINT_DIR))
        label = 'best_validation_loss'
        if prefix is None:
            raise FileNotFoundError('No validation-best joint checkpoint.')
        expected_epoch = None
    else:
        state = read_json(FINAL_STATE)
        prefix = state['checkpoint']
        expected_epoch = int(state['epoch'])
        label = 'final'
    files = checkpoint_files(prefix)
    hashes = {p.name: file_sha256(p) for p in files}
    print('Selected joint checkpoint:', prefix)
    model = build_joint_ensemble(sources)
    ckpt = make_checkpoint(model)
    completed = restore_checkpoint(model, ckpt, prefix, int(config['steps_per_epoch']))
    if expected_epoch is not None and completed != expected_epoch:
        raise RuntimeError('Final checkpoint epoch differs from final state.')
    validation_loss = float(ckpt.validation_loss.numpy())
    if not np.isfinite(validation_loss):
        raise ValueError('Invalid validation loss in checkpoint.')
    if any(file_sha256(p) != hashes[p.name] for p in files):
        raise RuntimeError('Checkpoint changed during restoration.')
    branches = [model.get_layer(name + '_UNet_branch') for name in BRANCHES]
    generator = ImageMaskGenerator(test_images, test_masks, batch_size=args.batch_size,
        target_shape=IMAGE_SIZE, mask_threshold=MASK_THRESHOLD, shuffle=False)
    directory = RESULTS_DIR / 'Test_Results' / f'{label}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    directory.mkdir(parents=True, exist_ok=False)
    probability_path = directory / 'averaged_probabilities.npy'
    average = np.lib.format.open_memmap(probability_path, mode='w+', dtype=np.float32,
                                       shape=(1000, *IMAGE_SIZE, 1))
    print(f'Evaluating {len(test_images)} test images in {len(generator)} batches.')
    # Use the restored fine-tuned branches, NOT the original H5 predictions.
    # Inference-only calls disable dropout and freeze all BatchNorm statistics.
    for b in range(len(generator)):
        x, y = generator[b]
        start = b * generator.batch_size
        summed = np.zeros(y.shape, dtype=np.float32)
        for branch in branches:
            probability = np.asarray(branch(x, training=False), dtype=np.float32)
            if probability.shape != y.shape or not np.all(np.isfinite(probability)):
                raise ValueError(f'Invalid probabilities from {branch.name}')
            if np.min(probability) < 0 or np.max(probability) > 1:
                raise ValueError(f'Non-probability output from {branch.name}')
            summed += probability
        average[start:start+len(x)] = summed / len(branches)
        if (b+1) % 50 == 0 or b+1 == len(generator):
            print(f'Predictions processed: {start+len(x):,}/1,000', flush=True)
    average.flush()
    del branches, ckpt, model
    tf.keras.backend.clear_session()
    gc.collect()
    keras_results, metrics, native = evaluate_average(average, generator, directory, args, DATA_DIR, file_sha256)
    results = dict(status='COMPLETE', model_selection=label, checkpoint=str(prefix),
        checkpoint_sha256=hashes, completed_epochs=completed, checkpoint_validation_loss=validation_loss,
        dataset_manifest_sha256=manifest_hash, training_manifest_verified=True,
        tensorflow_version=tf.__version__, threshold=THRESHOLD, jaccard_cutoff=JACCARD_CUTOFF,
        number_of_test_images=1000, evaluation_resolution=list(IMAGE_SIZE),
        keras_metrics_matching_training=keras_results, dataset_and_image_weighted_metrics=metrics,
        source_models=sources['source_models'])
    if native is not None:
        results['native_resolution_metrics'] = native
        results['native_resolution_method'] = 'Bilinear resize probabilities, then threshold >=0.5.'
    atomic_write_json(directory / 'test_metrics.json', results)
    write_csv(directory / 'test_image_order.csv', [dict(index=i, image_file=Path(p).name)
                                                 for i,p in enumerate(test_images)])
    del average
    if not args.keep_probabilities:
        probability_path.unlink()
    print('Evaluation complete. Results:', directory)


if __name__ == '__main__':
    main()
