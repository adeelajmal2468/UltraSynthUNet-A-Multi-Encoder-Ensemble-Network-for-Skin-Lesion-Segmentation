"""Fixed equal-probability ensemble of five PRETRAINED binary U-Net branches.

This implements the user's original UltraSynthUNet averaging method:
    prediction = (DenseNet121 + DenseNet169 + DenseNet201
                  + NASNetLarge + ResNet50V2) / 5

No model.fit is needed, and no weights are changed. The script uses the
existing HAM10000_combined_aug_load.ImageMaskGenerator to cover every image.

To reduce GPU use, it runs ONE saved branch model at a time, accumulating its
predicted probabilities in a disk-backed temporary .npy array. It evaluates
the ensemble once after averaging all five models. Outputs include:
- ensemble_manifest.json with exact source model files and fusion definition
- metrics.json, per_image_metrics.csv, metrics.png, preview masks

Examples:
  python HAM10000_UNET_MultiEnsemble_Average_Evaluate.py --split test
  python HAM10000_UNET_MultiEnsemble_Average_Evaluate.py --split validation
  python HAM10000_UNET_MultiEnsemble_Average_Evaluate.py --split test --batch-size 1
  python HAM10000_UNET_MultiEnsemble_Average_Evaluate.py --split test --save-combined-h5

Requires the five separately trained .h5 models and TensorFlow 2.10.
For a *jointly trainable* ensemble, use the separate optional resumable file.
"""

import argparse
import csv
import gc
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from HAM10000_UNET_model import binary_iou, dice_coefficient

ROOT = Path(r'E:\HAM10000_seg\Weights')
RESULTS_ROOT = ROOT / 'UltraSynthUNet_Average'
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.5
MASK_THRESHOLD = 128
EPS = 1e-7

# First available path is used. Prefer _best.h5 (validation selection),
# not a model selected after looking at test scores.
MODEL_CANDIDATES = {
    'DenseNet121': [
        ROOT / 'DenseNet121' / 'HAM10000_DenseNet121_UNET_best.h5',
        ROOT / 'DenseNet121' / 'HAM10000_DenseNet121_UNET.h5',
        ROOT / 'HAM10000_DenseNet121_UNET.h5',  # legacy folder layout
    ],
    'DenseNet169': [
        ROOT / 'DenseNet169' / 'HAM10000_DenseNet169_UNET_best.h5',
        ROOT / 'DenseNet169' / 'HAM10000_DenseNet169_UNET.h5',
        ROOT / 'HAM10000_DenseNet169_UNET.h5',
    ],
    'DenseNet201': [
        ROOT / 'DenseNet201' / 'HAM10000_DenseNet201_UNET_best.h5',
        ROOT / 'DenseNet201' / 'HAM10000_DenseNet201_UNET.h5',
        ROOT / 'HAM10000_DenseNet201_UNET.h5',
    ],
    'NASNetLarge': [
        ROOT / 'NasNetLarge' / 'HAM10000_NasNetLarge_UNET_best.h5',
        ROOT / 'NASNetLarge' / 'HAM10000_NASNetLarge_UNET_best.h5',
        ROOT / 'NasNetLarge' / 'HAM10000_NasNetLarge_UNET.h5',
        ROOT / 'NASNetLarge' / 'HAM10000_NASNetLarge_UNET.h5',
        ROOT / 'HAM10000_NasNetLarge_UNET.h5',
        ROOT / 'HAM10000_NASNetLarge_UNET.h5',
    ],
    'ResNet50V2': [
        ROOT / 'ResNet50V2' / 'HAM10000_ResNet50V2_UNET_best.h5',
        ROOT / 'ResNet50V2' / 'HAM10000_ResNet50V2_UNET.h5',
        ROOT / 'HAM10000_ResNet50V2_UNET.h5',
    ],
}


def select_sources():
    selected, missing = {}, []
    for name, paths in MODEL_CANDIDATES.items():
        match = next((p for p in paths if p.is_file()), None)
        if match is None:
            missing.append('{}:\n  {}'.format(name, '\n  '.join(map(str, paths))))
        else:
            selected[name] = match
            print('  {}: {}'.format(name, match))
    if missing:
        raise FileNotFoundError(
            'Cannot find these pretrained models. Edit MODEL_CANDIDATES:\n'
            + '\n'.join(missing)
        )
    return selected


def validate_branch(model, name):
    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError('{}: wrong input {}'.format(name, model.input_shape))
    if tuple(model.output_shape[1:]) != (224, 224, 1):
        raise ValueError('{}: wrong output {}'.format(name, model.output_shape))
    output_layer = model.layers[-1]
    activation = getattr(getattr(output_layer, 'activation', None), '__name__', None)
    if activation != 'sigmoid':
        raise ValueError('{}: output must be sigmoid probabilities, not {}'.format(name, activation))


def save_plot(scores, directory):
    names = ['pixel_accuracy', 'precision', 'recall', 'mean_image_dice', 'mean_image_iou']
    labels = ['Accuracy', 'Precision', 'Recall', 'Mean Dice', 'Mean IoU']
    values = [scores[key] for key in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, values)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('UltraSynthUNet: equal-average segmentation performance')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012,
                '{:.2f}%'.format(val * 100), ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(directory / 'metrics.png', dpi=250)
    plt.close(fig)


def save_preview(directory, cls, image, truth, prob, predicted):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    imgs = [image, truth, prob, predicted]
    labels = ['Input image', 'True mask', 'Average probability', 'Predicted mask']
    for i, (ax, img, label) in enumerate(zip(axes, imgs, labels)):
        if i == 0:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ax.set_title(label)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(directory / 'preview_class_{}.png'.format(cls), dpi=150)
    plt.close(fig)


def accumulate_predictions(sources, generator, destination):
    n_images = len(generator.image_paths)
    shape = (n_images, 224, 224, 1)
    # The disk-backed array makes it possible to run only one large model
    # at a time (much smaller GPU memory footprint than five at once).
    average = np.lib.format.open_memmap(
        str(destination), mode='w+', dtype=np.float32, shape=shape
    )
    total = len(sources)
    for branch_index, (name, file_path) in enumerate(sources.items()):
        print('\nBranch {}/{}: {}'.format(branch_index + 1, total, name))
        branch = tf.keras.models.load_model(str(file_path), compile=False)
        validate_branch(branch, name)
        for batch_index in range(len(generator)):
            x_batch, _ = generator[batch_index]
            p = np.asarray(branch.predict_on_batch(x_batch), dtype=np.float32)
            if p.shape != (len(x_batch), 224, 224, 1):
                raise ValueError('{} predicted {}'.format(name, p.shape))
            if not np.all(np.isfinite(p)) or np.min(p) < -EPS or np.max(p) > 1 + EPS:
                raise ValueError('{} generated invalid probabilities'.format(name))
            start = batch_index * generator.batch_size
            end = start + len(x_batch)
            if branch_index == 0:
                average[start:end] = p / total
            else:
                average[start:end] += p / total
            if (batch_index + 1) % 100 == 0 or batch_index + 1 == len(generator):
                print('  completed {}/{} batches'.format(batch_index + 1, len(generator)),
                      flush=True)
        average.flush()
        del branch
        tf.keras.backend.clear_session()
        gc.collect()
    return average


def evaluate_saved_average(average, generator, directory, split):
    samples = 0
    tp = fp = tn = fn = 0
    iou_sum = dice_sum = bce_sum = 0.0
    preview_done = set()
    per_image_file = directory / 'per_image_metrics.csv'
    with per_image_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'file_name', 'folder', 'iou', 'dice_f1', 'pixel_accuracy',
            'precision', 'recall', 'tp', 'fp', 'tn', 'fn',
        ])
        writer.writeheader()
        for batch_index in range(len(generator)):
            x, y = generator[batch_index]
            begin = batch_index * generator.batch_size
            end = begin + len(x)
            probs = np.asarray(average[begin:end])
            truth = y[..., 0] >= 0.5
            predicted = probs[..., 0] >= THRESHOLD
            truth_flat = truth.reshape(len(x), -1)
            pred_flat = predicted.reshape(len(x), -1)
            true_positive = np.count_nonzero(truth_flat & pred_flat, axis=1)
            false_positive = np.count_nonzero(~truth_flat & pred_flat, axis=1)
            true_negative = np.count_nonzero(~truth_flat & ~pred_flat, axis=1)
            false_negative = np.count_nonzero(truth_flat & ~pred_flat, axis=1)
            for j in range(len(x)):
                a, b, c, d = map(int, (
                    true_positive[j], false_positive[j],
                    true_negative[j], false_negative[j],
                ))
                pidx = begin + j
                name = Path(generator.image_paths[pidx]).name
                folder = Path(generator.image_paths[pidx]).parent.parent.name
                img_iou = (a + EPS) / (a + b + d + EPS)
                img_dice = (2 * a + EPS) / (2 * a + b + d + EPS)
                img_precision = a / (a + b) if a + b else 0.0
                img_recall = a / (a + d) if a + d else 0.0
                img_accuracy = (a + c) / (a + b + c + d)
                writer.writerow({
                    'file_name': name, 'folder': folder, 'iou': img_iou,
                    'dice_f1': img_dice, 'pixel_accuracy': img_accuracy,
                    'precision': img_precision, 'recall': img_recall,
                    'tp': a, 'fp': b, 'tn': c, 'fn': d,
                })
                if folder not in preview_done:
                    save_preview(directory, folder, x[j], y[j, ..., 0],
                                 probs[j, ..., 0], predicted[j])
                    preview_done.add(folder)
                tp += a
                fp += b
                tn += c
                fn += d
                iou_sum += img_iou
                dice_sum += img_dice
                samples += 1
            pclip = np.clip(probs, EPS, 1 - EPS)
            bce_sum += float(np.sum(
                -y * np.log(pclip) - (1 - y) * np.log(1 - pclip),
                dtype=np.float64,
            ))
            if (batch_index + 1) % 100 == 0 or batch_index + 1 == len(generator):
                print('Evaluation: {}/{} batches'.format(batch_index + 1, len(generator)),
                      flush=True)

    def ratio(top, bottom, empty_value=0.0):
        return float(top / bottom) if bottom else float(empty_value)

    result = {
        'split': split, 'images': samples,
        'mean_image_iou': ratio(iou_sum, samples),
        'mean_image_dice': ratio(dice_sum, samples),
        'global_iou': ratio(tp, tp + fp + fn, 1.0),
        'global_dice': ratio(2 * tp, 2 * tp + fp + fn, 1.0),
        'pixel_accuracy': ratio(tp + tn, tp + fp + tn + fn),
        'precision': ratio(tp, tp + fp),
        'recall': ratio(tp, tp + fn),
        'binary_crossentropy': ratio(bce_sum, samples * 224 * 224),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
    }
    with (directory / 'metrics.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    save_plot(result, directory)
    return result


def save_combined_model_h5(sources, destination):
    """Optional: saves one monolithic 5-branch average model. Very RAM/VRAM heavy."""
    print('\nSaving optional monolithic ensemble file (high memory use)...')
    tf.keras.backend.clear_session()
    branches = []
    for key, filepath in sources.items():
        m = tf.keras.models.load_model(str(filepath), compile=False)
        validate_branch(m, key)
        wrapped = tf.keras.Model(m.inputs, m.outputs, name=key + '_ensemble_branch')
        wrapped.trainable = False
        branches.append(wrapped)
    inputs = tf.keras.Input(shape=(224, 224, 3), name='RGB_input')
    output = tf.keras.layers.Average(name='mean_probability')([m(inputs) for m in branches])
    ensemble = tf.keras.Model(inputs=inputs, outputs=output,
                              name='UltraSynthUNet_Average')
    ensemble.compile(
        optimizer=tf.keras.optimizers.Adamax(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=[tf.keras.metrics.BinaryAccuracy(name='binary_accuracy'),
                 binary_iou, dice_coefficient,
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')],
    )
    tmp = destination.with_name(destination.stem + '.saving.h5')
    ensemble.save(str(tmp), include_optimizer=False)
    os.replace(str(tmp), str(destination))
    print('Saved', destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['test', 'validation'], default='test')
    parser.add_argument('--batch-size', type=int, default=2,
                        help='Reduce to 1 if NASNetLarge has a memory error')
    parser.add_argument('--keep-probabilities', action='store_true',
                        help='Keep the large disk-backed .npy probability file')
    parser.add_argument('--save-combined-h5', action='store_true',
                        help='Optionally save monolithic frozen ensemble .h5; high RAM usage')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be >=1')
    directory = RESULTS_ROOT / args.split
    directory.mkdir(parents=True, exist_ok=True)

    print('TensorFlow:', tf.__version__)
    for gpu in tf.config.list_physical_devices('GPU'):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    sources = select_sources()

    # The loader indexes train/validation/test paths but does not load full arrays.
    from HAM10000_combined_aug_load import (
        ImageMaskGenerator, val_images, val_masks, test_images, test_masks
    )
    if args.split == 'test':
        image_paths, mask_paths = test_images, test_masks
    else:
        image_paths, mask_paths = val_images, val_masks
    generator = ImageMaskGenerator(
        image_paths, mask_paths, batch_size=args.batch_size,
        target_shape=IMAGE_SIZE, mask_threshold=MASK_THRESHOLD, shuffle=False,
    )
    x0, y0 = generator[0]
    if x0.shape[1:] != (224, 224, 3) or y0.shape[1:] != (224, 224, 1):
        raise ValueError('Unexpected loader shapes: {}, {}'.format(x0.shape, y0.shape))
    print('Split:', args.split, 'images:', len(image_paths),
          'batches:', len(generator), 'batch size:', args.batch_size)

    manifest = {
        'method': 'fixed equal-weight average of five binary lesion probability masks',
        'trainable_fusion_parameters': 0,
        'source_checkpoint_selection': 'validation-best when available, otherwise final',
        'models': {name: str(path) for name, path in sources.items()},
        'input_shape': [224, 224, 3], 'output_shape': [224, 224, 1],
        'split': args.split, 'threshold': THRESHOLD, 'number_of_images': len(image_paths),
    }
    with (directory / 'ensemble_manifest.json').open('w', encoding='utf-8') as file:
        json.dump(manifest, file, indent=2)

    probability_path = directory / 'ensemble_probabilities_temp.npy'
    try:
        average = accumulate_predictions(sources, generator, probability_path)
        results = evaluate_saved_average(average, generator, directory, args.split)
        print('\n=== IMAGE-WEIGHTED AND DATASET-WIDE RESULTS ===')
        for key in ['mean_image_iou', 'mean_image_dice', 'global_iou',
                    'global_dice', 'pixel_accuracy', 'precision', 'recall']:
            print('  {:>18}: {:.6f}'.format(key, results[key]))
        print('  binary_crossentropy: {:.6f}'.format(results['binary_crossentropy']))
        print('Results saved in:', directory)
    finally:
        if 'average' in locals():
            del average
        gc.collect()
        if probability_path.exists() and not args.keep_probabilities:
            try:
                probability_path.unlink()
            except PermissionError:
                print('Temporary file is still open:', probability_path)
    if args.save_combined_h5:
        save_combined_model_h5(sources, RESULTS_ROOT / 'HAM10000_UltraSynthUNet.h5')


if __name__ == '__main__':
    main()
