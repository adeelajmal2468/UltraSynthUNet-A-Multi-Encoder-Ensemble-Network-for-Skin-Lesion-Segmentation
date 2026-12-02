"""UltraSynthUNet joint decoder fine-tuning (TensorFlow/Keras 2.10).

Build from the five original, independently trained ISIC2018 final H5 models.
All encoder layers are frozen. All five decoders and output heads are trained
through the equal probability average. No branch architecture is changed.
"""
import json
import os
from pathlib import Path

import tensorflow as tf
from ISIC2018_UNET_model import binary_iou, dice_coefficient

ROOT = Path(r"E:\ISIC2018_seg")
RESULTS_DIR = ROOT / "Weights_UltraSynthUNet_Joint"
BRANCHES = ("DenseNet121", "DenseNet169", "DenseNet201", "NASNetLarge", "ResNet50V2")
MODEL_PATHS = {name: ROOT / "Weights" / f"ISIC2018_{name}_UNET.h5" for name in BRANCHES}
IMAGE_SIZE = (224, 224)
MASK_THRESHOLD = 128
FINE_TUNE_LR = 0.0001
MODEL_NAME = "UltraSynthUNet_JointFineTune"
CHECKPOINT_DIR = RESULTS_DIR / "tf_resume_checkpoints"
BEST_CHECKPOINT_DIR = RESULTS_DIR / "tf_best_checkpoint"
SOURCE_MANIFEST = RESULTS_DIR / "source_models.json"
RUN_CONFIG = RESULTS_DIR / "ISIC2018_UltraSynthUNetJoint_UNET_run_config.json"
BEST_STATE = RESULTS_DIR / "ISIC2018_UltraSynthUNetJoint_UNET_best_state.json"
FINAL_STATE = RESULTS_DIR / "ISIC2018_UltraSynthUNetJoint_UNET_final_state.json"
FINAL_SAVEDMODEL_DIR = RESULTS_DIR / "ISIC2018_UltraSynthUNetJoint_SavedModel"


def atomic_write_json(path, payload):
    tmp = path.with_suffix(".tmp.json")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def select_sources(manifest_hash, file_sha256, require_existing=False):
    """Verify immutable source H5 identities, not the fixed-average H5."""
    if SOURCE_MANIFEST.is_file():
        saved = read_json(SOURCE_MANIFEST)
        if saved['dataset_manifest_sha256'] != manifest_hash or saved['branch_order'] != list(BRANCHES):
            raise ValueError('Source manifest dataset or branch order mismatch.')
        for name in BRANCHES:
            source = saved['source_models'][name]
            path = Path(source['model_path'])
            if not path.is_file() or file_sha256(path) != source['model_sha256']:
                raise ValueError(f'{name}: original H5 missing or changed: {path}')
        return saved
    if require_existing:
        raise FileNotFoundError(f'Required source manifest missing: {SOURCE_MANIFEST}')
    missing = [str(p) for p in MODEL_PATHS.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing original H5 models:\n' + '\n'.join(missing))
    sources = {}
    for name, path in MODEL_PATHS.items():
        config_path = path.parent / f'ISIC2018_{name}_UNET_run_config.json'
        verified = False
        if config_path.is_file():
            config = read_json(config_path)
            if config['dataset_manifest_sha256'] != manifest_hash or config['model'] != name + '_Binary_UNet':
                raise ValueError(f'{name}: source model configuration mismatch.')
            verified = True
        else:
            print(f'WARNING: {name}: original training config unavailable; dataset provenance not verified.')
        sources[name] = dict(model_path=str(path), model_sha256=file_sha256(path),
                             training_manifest_verified=verified, weight=0.2)
    return dict(dataset_manifest_sha256=manifest_hash, branch_order=list(BRANCHES),
                source_models=sources, fusion='equal probability average',
                selection='final', training='joint decoder fine-tuning')


def validate_branch(model, name):
    if (model.name != name + '_Binary_UNet' or
            tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 3) or
            tuple(model.output_shape[1:]) != (*IMAGE_SIZE, 1)):
        raise ValueError(f'{name}: unexpected model name or input/output shapes.')
    if getattr(getattr(model.layers[-1], 'activation', None), '__name__', None) != 'sigmoid':
        raise ValueError(f'{name}: expected sigmoid output.')


def build_joint_ensemble(source_manifest):
    branches = []
    for name in BRANCHES:
        path = source_manifest['source_models'][name]['model_path']
        print(f'Loading {name}: {path}', flush=True)
        original = tf.keras.models.load_model(path, compile=False)
        validate_branch(original, name)
        branch = tf.keras.Model(original.inputs, original.outputs, name=name + '_UNet_branch')
        branch.trainable = True
        # DenseNet121 uses binary_mask; all four others use binary_segmentation_mask.
        for layer in branch.layers:
            layer.trainable = layer.name.startswith('decoder') or layer.name in (
                'binary_mask', 'binary_segmentation_mask')
        head = branch.layers[-1]
        if not head.trainable or not head.trainable_weights:
            raise RuntimeError(f'{name}: output head is not trainable.')
        decoder_weights = [w for layer in branch.layers if layer.name.startswith('decoder')
                           for w in layer.trainable_weights]
        if not decoder_weights:
            raise RuntimeError(f'{name}: no trainable decoder weights found.')
        expected = {id(w) for w in decoder_weights + list(head.trainable_weights)}
        if {id(w) for w in branch.trainable_weights} != expected:
            raise RuntimeError(f'{name}: unexpected trainable encoder variables.')
        print(f'  Trainable decoder/head parameters: {sum(w.shape.num_elements() for w in branch.trainable_weights):,}')
        branches.append(branch)
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name='ensemble_rgb_input')
    # Do not force training=False here: decoder dropout must work during fit.
    output = tf.keras.layers.Average(name='equal_weight_probability_average')(
        [branch(inputs) for branch in branches])
    model = tf.keras.Model(inputs, output, name=MODEL_NAME)
    model.compile(optimizer=tf.keras.optimizers.Adamax(learning_rate=FINE_TUNE_LR),
                  loss='binary_crossentropy', metrics=[
                      tf.keras.metrics.BinaryAccuracy(name='binary_accuracy'),
                      binary_iou, dice_coefficient,
                      tf.keras.metrics.Precision(name='precision'),
                      tf.keras.metrics.Recall(name='recall')])
    print('Model:', model.name, 'input:', model.input_shape, 'output:', model.output_shape)
    print('Total parameters:', model.count_params())
    print('Trainable parameters:', sum(w.shape.num_elements() for w in model.trainable_weights))
    return model


def make_checkpoint(model):
    # TF 2.10 legacy Adamax: materialize slots before restoration so missing
    # optimizer state cannot be silently replaced by fresh momentum variables.
    model.optimizer._create_all_weights(model.trainable_variables)
    return tf.train.Checkpoint(model=model, optimizer=model.optimizer,
        completed_epochs=tf.Variable(0, dtype=tf.int64, trainable=False, name='completed_epochs'),
        validation_loss=tf.Variable(float('inf'), dtype=tf.float64, trainable=False, name='validation_loss'))


def restore_checkpoint(model, checkpoint, path, train_steps):
    status = checkpoint.restore(str(path))
    status.assert_existing_objects_matched()
    # Metric variables can be created lazily by Keras; model/optimizer slots
    # are already built and covered by assert_existing_objects_matched().
    status.expect_partial()
    completed = int(checkpoint.completed_epochs.numpy())
    iterations = int(model.optimizer.iterations.numpy())
    if completed < 1 or iterations != completed * train_steps:
        raise RuntimeError(f'Invalid checkpoint: epochs={completed}, iterations={iterations}, expected={completed*train_steps}')
    print(f'Restored {path}: epoch {completed}, optimizer iterations {iterations:,}')
    return completed


def configure_gpu(cpu=False):
    if cpu:
        tf.config.set_visible_devices([], 'GPU')
    for gpu in tf.config.list_physical_devices('GPU') if not cpu else []:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except (RuntimeError, ValueError) as exc:
            print('GPU memory growth could not be set:', exc)
    print('TensorFlow version:', tf.__version__)
