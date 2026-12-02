"""Evaluate the fixed equal-probability UltraSynthUNet ensemble on ISIC2018.

Default: all five FINAL H5 models; all 1,000 test pairs at 224 x 224.
No training, gradient updates, or modification of the source models.
One branch is loaded at a time; a disk-backed float32 array stores the sum.
All five sigmoid probability maps are averaged before thresholding at 0.5.
After evaluation, export the complete frozen five-branch H5 model on CPU.

Options:
  --final                 Explicitly use final models (also the default).
  --best                  Use all five validation-best models, no fallback.
  --split validation      Evaluate the predefined 100-image validation split.
  --batch-size 1           Reduce inference memory if necessary (default 2).
  --native-resolution     Also score resized probabilities on original masks.
  --keep-probabilities    Keep the averaged .npy file for subsequent analysis.
  --save-combined-h5      Save the complete ensemble H5 (also the default).
  --no-save-combined-h5   Evaluate only, without exporting a combined model.
  --save-only             Export the ensemble H5 without running evaluation.

Requires TensorFlow 2.10 and the existing ISIC2018 loader and metric module.
"""
import argparse
import csv
import gc
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import tensorflow as tf

from ISIC2018_UNET_model import binary_iou, dice_coefficient

ROOT = Path(r"E:\ISIC2018_seg")
RESULTS_ROOT = ROOT / "Weights_UltraSynthUNet_Average"
IMAGE_SIZE = (224, 224)
MASK_THRESHOLD = 128
THRESHOLD = 0.5
JACCARD_CUTOFF = 0.65
EPSILON = 1e-7
BATCH_SIZE = 2
NUM_PREVIEWS = 10
BRANCHES = ("DenseNet121", "DenseNet169", "DenseNet201", "NASNetLarge", "ResNet50V2")
MODEL_PATHS = {
    name: ROOT / "Weights" / f"ISIC2018_{name}_UNET.h5"
    for name in BRANCHES
}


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


def select_sources(selection, manifest_hash, file_sha256):
    """Require every branch; never silently substitute or mix checkpoints."""
    paths = {name: (path if selection == 'final' else
                    path.with_name(path.stem + '_best.h5'))
             for name, path in MODEL_PATHS.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing required H5 models (edit MODEL_PATHS if moved):\n' +
                                '\n'.join(missing))
    sources = {}
    for name, path in paths.items():
        prefix = f'ISIC2018_{name}_UNET'
        config_path = path.parent / (prefix + '_run_config.json')
        verified = False
        if config_path.is_file():
            with config_path.open(encoding='utf-8') as f:
                config = json.load(f)
            if config['dataset_manifest_sha256'] != manifest_hash:
                raise ValueError(f'{name}: dataset manifest differs from training run.')
            if config.get('model') != name + '_Binary_UNet':
                raise ValueError(f'{name}: unexpected model in run configuration.')
            verified = True
        elif selection == 'final':
            print(f'WARNING: {name}: run config missing; cannot verify training manifest. '
                  'Evaluating final model anyway.')
        else:
            raise FileNotFoundError(f'Run configuration missing: {config_path}')
        model_hash = file_sha256(path)
        best_state = None
        if selection == 'best_validation_loss':
            with (path.parent / (prefix + '_best_state.json')).open(encoding='utf-8') as f:
                best_state = json.load(f)
            if best_state.get('model_sha256') != model_hash:
                raise ValueError(f'{name}: validation-best checkpoint checksum differs.')
        sources[name] = dict(model_path=str(path), model_sha256=model_hash,
                             training_manifest_verified=verified, best_state=best_state,
                             weight=1.0 / len(BRANCHES))
        print(f'  {name}: {path}')
    return sources


def validate_branch(model, name):
    if (model.name != name + '_Binary_UNet' or
            tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 3) or
            tuple(model.output_shape[1:]) != (*IMAGE_SIZE, 1)):
        raise ValueError(f'{name}: unexpected model {model.name}, '
                         f'input {model.input_shape}, output {model.output_shape}.')
    activation = getattr(getattr(model.layers[-1], 'activation', None), '__name__', None)
    if activation != 'sigmoid':
        raise ValueError(f'{name}: output must be sigmoid probabilities, got {activation}.')


def accumulate_predictions(sources, generator, average):
    """Use the same unshuffled image order for all five passes."""
    n = len(generator.image_paths)
    expected_order = np.arange(n)
    if generator.shuffle or not np.array_equal(generator.indices, expected_order):
        raise ValueError('The ensemble requires an unshuffled generator.')
    for branch_index, (name, source) in enumerate(sources.items()):
        print(f'\nBranch {branch_index+1}/{len(sources)}: {name}', flush=True)
        tf.keras.backend.clear_session()
        branch = None
        try:
            branch = tf.keras.models.load_model(source['model_path'], compile=False)
            validate_branch(branch, name)
            seen = 0
            for b in range(len(generator)):
                x, y = generator[b]
                p = np.asarray(branch.predict_on_batch(x), dtype=np.float32)
                if (p.shape != y.shape or p.shape[1:] != (*IMAGE_SIZE, 1)
                        or not np.all(np.isfinite(p))
                        or np.any(p < 0.0) or np.any(p > 1.0)):
                    raise ValueError(f'{name}: invalid predictions at batch {b+1}.')
                start = b * generator.batch_size
                end = start + len(x)
                if start != seen or not np.array_equal(generator.indices[start:end],
                                                       expected_order[start:end]):
                    raise RuntimeError('Image ordering changed during inference.')
                # Match the archived HAM10000 fixed-average approach.
                if branch_index == 0:
                    average[start:end] = p / len(sources)
                else:
                    average[start:end] += p / len(sources)
                seen = end
                if (b+1) % 50 == 0 or b+1 == len(generator):
                    print(f'  {b+1:,}/{len(generator):,} batches; {seen:,}/{n:,} images', flush=True)
            if seen != n:
                raise RuntimeError(f'{name}: incomplete inference ({seen}/{n}).')
            average.flush()
        finally:
            del branch
            tf.keras.backend.clear_session()
            gc.collect()
    # Avoid tiny float32 accumulation overshoots; no thresholding at this stage.
    for b in range(len(generator)):
        start = b * generator.batch_size
        end = min(start + generator.batch_size, n)
        np.clip(average[start:end], 0.0, 1.0, out=average[start:end])
    average.flush()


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


def save_combined_model_h5(sources, destination, file_sha256):
    """Save all five trained branches and the fixed Average layer in one H5.

    As in the HAM10000 exporter, each source model is wrapped in its own
    uniquely named frozen Keras submodel. CPU placement avoids allocating all
    five sets of model weights on the GPU simultaneously.
    """
    print('\nSaving complete frozen UltraSynthUNet H5 model on CPU...', flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.stem + '.saving.h5')
    tf.keras.backend.clear_session()
    gc.collect()
    branches = []
    model = wrapped = ensemble = inputs = output = None
    try:
        with tf.device('/CPU:0'):
            for name, source in sources.items():
                print(f'  Loading {name} for combined model export...', flush=True)
                if file_sha256(Path(source['model_path'])) != source['model_sha256']:
                    raise ValueError(f'{name}: source H5 changed since selection.')
                model = tf.keras.models.load_model(source['model_path'], compile=False)
                validate_branch(model, name)
                wrapped = tf.keras.Model(model.inputs, model.outputs,
                                         name=name + '_ensemble_branch')
                wrapped.trainable = False
                branches.append(wrapped)
            inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name='RGB_input')
            output = tf.keras.layers.Average(name='mean_probability')(
                [branch(inputs, training=False) for branch in branches])
            ensemble = tf.keras.Model(inputs=inputs, outputs=output,
                                      name='UltraSynthUNet_Average')
            ensemble.trainable = False
            if len(branches) != len(BRANCHES) or ensemble.trainable_weights:
                raise RuntimeError('Expected five frozen branches.')
            if tuple(ensemble.output_shape[1:]) != (*IMAGE_SIZE, 1):
                raise ValueError('Unexpected ensemble output dimensions.')
            ensemble.save(str(tmp), include_optimizer=False)
        tmp.replace(destination)
        print('Saved complete ensemble model:', destination, flush=True)
        return destination
    finally:
        if tmp.exists():
            tmp.unlink()
        del ensemble, output, inputs, wrapped, model, branches
        tf.keras.backend.clear_session()
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument('--final', action='store_true', help='Use all final models (default).')
    selection_group.add_argument('--best', action='store_true', help='Use all validation-best models.')
    parser.add_argument('--split', choices=['test', 'validation'], default='test')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    parser.add_argument('--native-resolution', action='store_true')
    parser.add_argument('--keep-probabilities', action='store_true')
    export_group = parser.add_mutually_exclusive_group()
    export_group.add_argument('--save-combined-h5', dest='save_combined_h5',
                              action='store_true', help='Export the complete H5 (default).')
    export_group.add_argument('--no-save-combined-h5', dest='save_combined_h5',
                              action='store_false', help='Only evaluate; do not export H5.')
    parser.set_defaults(save_combined_h5=True)
    parser.add_argument('--save-only', action='store_true',
                        help='Export complete H5 without repeating inference or evaluation.')
    args = parser.parse_args()
    if args.save_only and not args.save_combined_h5:
        parser.error('--save-only cannot be combined with --no-save-combined-h5')
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    print('TensorFlow version:', tf.__version__)
    for gpu in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except (RuntimeError, ValueError) as exc:
            print('GPU memory growth could not be set:', exc)
    from ISIC2018_combined_aug_load import (DATA_DIR, file_sha256, ImageMaskGenerator,
                                           val_images, val_masks, test_images, test_masks)
    image_paths, mask_paths = ((test_images, test_masks) if args.split == 'test'
                               else (val_images, val_masks))
    n = 1000 if args.split == 'test' else 100
    if len(image_paths) != n or len(mask_paths) != n:
        raise ValueError(f'Expected all {n:,} official {args.split} pairs.')
    generator = ImageMaskGenerator(image_paths, mask_paths, batch_size=args.batch_size,
                                   target_shape=IMAGE_SIZE, mask_threshold=MASK_THRESHOLD,
                                   shuffle=False)
    selection = 'best_validation_loss' if args.best else 'final'
    manifest_hash = file_sha256(DATA_DIR / 'augmentation_manifest.csv')
    print('Selected source models:', selection)
    sources = select_sources(selection, manifest_hash, file_sha256)
    combined_path = RESULTS_ROOT / ('ISIC2018_UltraSynthUNet_Average_best.h5' if args.best
                                    else 'ISIC2018_UltraSynthUNet_Average.h5')
    if args.save_only:
        save_combined_model_h5(sources, combined_path, file_sha256)
        return
    print(f'Split: {args.split}; {n:,} images in {len(generator):,} batches; batch size {args.batch_size}')
    directory = RESULTS_ROOT / ('Test_Results' if args.split == 'test' else 'Validation_Results') / (
        f'{selection}_{datetime.now():%Y%m%d_%H%M%S_%f}')
    directory.mkdir(parents=True, exist_ok=False)
    needed = n * IMAGE_SIZE[0] * IMAGE_SIZE[1] * np.dtype(np.float32).itemsize
    if shutil.disk_usage(directory).free < needed + 64 * 1024**2:
        raise OSError(f'Insufficient free disk space for probability cache: {needed:,} bytes plus outputs.')
    manifest = dict(status='RUNNING', method='fixed equal-weight average of five sigmoid probability maps',
                    fusion_trainable_parameters=0, training_performed=False, model_selection=selection,
                    models=sources, branch_order=list(sources), split=args.split, number_of_images=n,
                    dataset_manifest_sha256=manifest_hash, tensorflow_version=tf.__version__,
                    evaluation_resolution=list(IMAGE_SIZE), batch_size=args.batch_size,
                    threshold=THRESHOLD, jaccard_cutoff=JACCARD_CUTOFF,
                    probability_dtype='float32', image_order='test_image_order.csv',
                    probability_file='ensemble_probabilities.npy' if args.keep_probabilities else None)
    manifest_path = directory / 'ensemble_manifest.json'
    write_csv(directory / 'test_image_order.csv', [dict(index=i, image_file=Path(p).name)
                                                    for i, p in enumerate(image_paths)])
    with manifest_path.open('w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
    probability_path = directory / 'ensemble_probabilities_temp.npy'
    average = None
    complete = False
    try:
        average = np.lib.format.open_memmap(str(probability_path), mode='w+', dtype=np.float32,
                                           shape=(n, *IMAGE_SIZE, 1))
        accumulate_predictions(sources, generator, average)
        print('\nAll five branches completed. Evaluating averaged probabilities.', flush=True)
        keras_results, metrics, native_metrics = evaluate_average(
            average, generator, directory, args, DATA_DIR, file_sha256)
        average.flush()
        del average
        average = None
        gc.collect()
        if args.keep_probabilities:
            probability_path.replace(directory / 'ensemble_probabilities.npy')
        results = dict(manifest, status='COMPLETE',
                       keras_metrics_matching_training=keras_results,
                       dataset_and_image_weighted_metrics=metrics)
        if native_metrics is not None:
            results['native_resolution_metrics'] = native_metrics
            results['native_resolution_method'] = ('Bilinear resize of 224x224 probabilities, '
                                                   'threshold >=0.5, compare with original mask.')
        with (directory / 'test_metrics.json').open('w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, allow_nan=False)
        complete = True
        manifest['status'] = 'COMPLETE'
        with manifest_path.open('w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
        print('\nEvaluation complete. Results:', directory)
    except BaseException as exc:
        manifest['status'] = 'FAILED'
        manifest['error'] = str(exc)
        with manifest_path.open('w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
        raise
    finally:
        if average is not None:
            del average
        gc.collect()
        # Never keep an incomplete average under the final probability filename.
        if probability_path.exists():
            try:
                probability_path.unlink()
            except PermissionError:
                print('WARNING: Temporary probability file still open:', probability_path)
        if not complete and (directory / 'ensemble_probabilities.npy').exists():
            (directory / 'ensemble_probabilities.npy').unlink()

    # Export after evaluation so an H5 serialization failure cannot invalidate
    # the already completed evaluation or delete its saved results.
    if args.save_combined_h5:
        try:
            save_combined_model_h5(sources, combined_path, file_sha256)
        except Exception:
            print('Evaluation results are complete and retained. Combined H5 export failed. '
                  'Use --save-only to retry the export without repeating evaluation.', flush=True)
            raise


if __name__ == '__main__':
    main()
