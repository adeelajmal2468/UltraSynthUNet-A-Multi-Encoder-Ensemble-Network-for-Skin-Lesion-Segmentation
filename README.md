<div align="center">

# UltraSynthUNet

### A Multi-Encoder Ensemble Network for Skin Lesion Segmentation

*Dermoscopy · Deep Learning · Medical Image Segmentation*

[![Python](https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.10-D00000?style=flat-square&logo=keras&logoColor=white)](https://keras.io/)
[![HAM10000](https://img.shields.io/badge/Dataset-HAM10000-087E8B?style=flat-square)](https://doi.org/10.7910/DVN/DBW86T)
[![ISIC2018](https://img.shields.io/badge/Dataset-ISIC2018-087E8B?style=flat-square)](https://challenge.isic-archive.com/landing/2018/)
[![Source Code DOI](https://img.shields.io/badge/Source%20Code-10.5281%2Fzenodo.24739991-007EC6)](https://doi.org/10.5281/zenodo.24739991)
[![Data Splits DOI](https://img.shields.io/badge/Data%20Splits-10.5281%2Fzenodo.24743219-007EC6)](https://doi.org/10.5281/zenodo.24743219)
[![Trained Model Weights DOI](https://img.shields.io/badge/Model%20Weights-10.5281%2Fzenodo.24740509-007EC6)](https://doi.org/10.5281/zenodo.24740509)

[Overview](#overview) · [Architecture](#model-architecture) · [Code directory](#code-directory) · [Installation](#installation) · [Datasets](#dataset-preparation) · [Training](#training) · [Evaluation](#evaluation) · [Reproducibility](#reproducibility) · [Software availability](#software-availability) · [Data and model availability](#data-and-model-availability) · [Citation](#citation-and-acknowledgements)

</div>

---

## Overview

Accurate delineation of skin lesions in dermoscopic images is an important step in computer assisted skin lesion analysis. Variations in lesion shape, size, colour, texture and boundary appearance make this a challenging segmentation problem.

UltraSynthUNet combines five encoder based U-Net segmentation branches into a single probability level ensemble. Each branch predicts a binary lesion mask from the same RGB image. The individual probability maps are averaged to produce the final segmentation prediction. The design allows the contribution of the ensemble to be studied alongside a conventional U-Net baseline and individual encoder based models.

This repository contains the implementation for the HAM10000 and ISIC2018 datasets. The scripts cover data preparation, model construction, individual branch training, fixed probability averaging, joint decoder fine-tuning, checkpoint recovery and quantitative evaluation. The two datasets are processed independently.

## Model architecture

The five branches use DenseNet121, DenseNet169, DenseNet201, NASNetLarge and ResNet50V2 as encoders. Each encoder is paired with a U-Net style decoder that generates a single channel sigmoid probability map. The conventional U-Net is a separate baseline and is not part of the five branch ensemble.

```mermaid
flowchart TD
    I[RGB dermoscopic image] --> A[DenseNet121 + U-Net]
    I --> B[DenseNet169 + U-Net]
    I --> C[DenseNet201 + U-Net]
    I --> D[NASNetLarge + U-Net]
    I --> E[ResNet50V2 + U-Net]
    A --> F[Equal probability averaging]
    B --> F
    C --> F
    D --> F
    E --> F
    F --> P[Lesion probability map]
    P --> M[Binary mask at threshold 0.5]
```

For an input image $x$, the ensemble probability at each pixel is

$$
P(x)=\frac{1}{5}\sum_{i=1}^{5}P_i(x).
$$

Two ensemble settings are provided in this code release:

| Setting | Description |
| :--- | :--- |
| Fixed probability averaging | Independently trained branches are combined without further training or modification of their parameters. |
| Joint decoder fine-tuning | The trained branches are combined through an averaging layer and optimized using the fused segmentation loss. Encoder layers remain frozen in the supplied implementation. |

The model builders initialize the encoders using ImageNet weights obtained through [TensorFlow Keras Applications](https://www.tensorflow.org/api_docs/python/tf/keras/applications). These are classification pretrained weights, not lesion segmentation weights. The segmentation branches are trained on the respective dermoscopy dataset before ensemble construction.

## Repository structure

The code is organized by dataset so that each workflow can be executed independently. All Python modules for a dataset should remain in the same directory because the scripts use local imports.

```text
UltraSynthUNet-A-Multi-Encoder-Ensemble-Network-for-Skin-Lesion-Segmentation/
├── README.md
├── requirements.txt
├── HAM10000/                         # HAM10000 implementation (27 Python files)
│   ├── Data_augmentation.py
│   ├── Split.py
│   ├── HAM10000_combined_aug_load.py
│   ├── HAM10000_UNET_model.py
│   ├── HAM10000_UNET_plus_*.py
│   ├── HAM10000_combined_aug_train_*.py
│   ├── HAM10000_combined_aug_test_*.py
│   ├── HAM10000_UNET_MultiEnsemble_Fixed_Average.py
│   ├── HAM10000_combined_aug_sanity_check.py
│   └── Verify_Model.py
└── ISIC2018/                         # ISIC2018 implementation (26 Python files)
    ├── ISIC2018_Dataset_Verification.py
    ├── ISIC2018_Data_Augmentation.py
    ├── ISIC2018_combined_aug_load.py
    ├── ISIC2018_UNET_model.py
    ├── ISIC2018_UNET_plus_*.py
    ├── ISIC2018_combined_aug_train_*.py
    ├── ISIC2018_combined_aug_test_*.py
    ├── ISIC2018_UNET_MultiEnsemble_Average_Evaluate.py
    ├── ISIC2018_UNET_MultiEnsemble_Joint_model.py
    └── Check_ISIC2018_Checkpoint.py
```

The wildcard entries summarize groups of scripts. The individual files are linked below.

## Code directory

### HAM10000

[Browse all HAM10000 scripts](HAM10000/)

| Model | Definition | Training | Testing |
| :--- | :--- | :--- | :--- |
| U-Net | [Architecture](HAM10000/HAM10000_UNET_model.py) | [Train](HAM10000/HAM10000_combined_aug_train_UNET.py) | [Evaluate](HAM10000/HAM10000_combined_aug_test_UNET.py) |
| DenseNet121 | [Architecture](HAM10000/HAM10000_UNET_plus_DenseNet121.py) | [Train](HAM10000/HAM10000_combined_aug_train_UNET_plus_DenseNet121.py) | [Evaluate](HAM10000/HAM10000_combined_aug_test_UNET_plus_DenseNet121.py) |
| DenseNet169 | [Architecture](HAM10000/HAM10000_UNET_plus_DenseNet169.py) | [Train](HAM10000/HAM10000_combined_aug_train_UNET_plus_DenseNet169.py) | [Evaluate](HAM10000/HAM10000_combined_aug_test_UNET_plus_DenseNet169.py) |
| DenseNet201 | [Architecture](HAM10000/HAM10000_UNET_plus_DenseNet201.py) | [Train](HAM10000/HAM10000_combined_aug_train_UNET_plus_DenseNet201.py) | [Evaluate](HAM10000/HAM10000_combined_aug_test_UNET_plus_DenseNet201.py) |
| NASNetLarge | [Architecture](HAM10000/HAM10000_UNET_plus_NasNetLarge.py) | [Train](HAM10000/HAM10000_combined_aug_train_UNET_plus_NasNetLarge.py) | [Evaluate](HAM10000/HAM10000_combined_aug_test_UNET_plus_NasNetLarge.py) |
| ResNet50V2 | [Architecture](HAM10000/HAM10000_UNET_plus_ResNet50v2.py) | [Train](HAM10000/HAM10000_combined_aug_train_UNET_plus_ResNet50v2.py) | [Evaluate](HAM10000/HAM10000_combined_aug_test_UNET_plus_ResNet50v2.py) |

| Additional script | Purpose |
| :--- | :--- |
| [Data augmentation](HAM10000/Data_augmentation.py) | Paired image and mask augmentation utility for a selected class. |
| [Split utility](HAM10000/Split.py) | Random class based 70/20/10 file splitting utility. Not a replacement for the exact study splits. |
| [Data loader](HAM10000/HAM10000_combined_aug_load.py) | Matches image and mask names and reads batches from disk. |
| [Sanity check](HAM10000/HAM10000_combined_aug_sanity_check.py) | Inspects example image and mask batches. |
| [Fixed average ensemble](HAM10000/HAM10000_UNET_MultiEnsemble_Fixed_Average.py) | Combines and evaluates the five trained branches. |
| [Joint ensemble training](HAM10000/HAM10000_combined_aug_train_UNET_MultiEnsemble_resumable.py) | Builds and jointly fine-tunes the ensemble with checkpoint recovery. |
| [Joint ensemble testing](HAM10000/HAM10000_combined_aug_test_UNET_MultiEnsemble_Joint.py) | Evaluates the exported joint SavedModel. |
| [Combined H5 ensemble testing](HAM10000/HAM10000_combined_aug_train_UNET_Multi-Ensemble_test.py) | Evaluates an exported H5 ensemble. Despite its filename, this is a testing script. |
| [SavedModel verification](HAM10000/Verify_Model.py) | Loads the joint SavedModel and checks a forward pass. |

### ISIC2018

[Browse all ISIC2018 scripts](ISIC2018/)

| Model | Definition | Training | Testing |
| :--- | :--- | :--- | :--- |
| U-Net | [Architecture](ISIC2018/ISIC2018_UNET_model.py) | [Train](ISIC2018/ISIC2018_combined_aug_train_UNET.py) | [Evaluate](ISIC2018/ISIC2018_combined_aug_test_UNET.py) |
| DenseNet121 | [Architecture](ISIC2018/ISIC2018_UNET_plus_DenseNet121.py) | [Train](ISIC2018/ISIC2018_combined_aug_train_DenseNet121_UNET.py) | [Evaluate](ISIC2018/ISIC2018_combined_aug_test_DenseNet121_UNET.py) |
| DenseNet169 | [Architecture](ISIC2018/ISIC2018_UNET_plus_DenseNet169.py) | [Train](ISIC2018/ISIC2018_combined_aug_train_DenseNet169_UNET.py) | [Evaluate](ISIC2018/ISIC2018_combined_aug_test_DenseNet169_UNET.py) |
| DenseNet201 | [Architecture](ISIC2018/ISIC2018_UNET_plus_DenseNet201.py) | [Train](ISIC2018/ISIC2018_combined_aug_train_DenseNet201_UNET.py) | [Evaluate](ISIC2018/ISIC2018_combined_aug_test_DenseNet201_UNET.py) |
| NASNetLarge | [Architecture](ISIC2018/ISIC2018_UNET_plus_NASNetLarge.py) | [Train](ISIC2018/ISIC2018_combined_aug_train_NASNetLarge_UNET.py) | [Evaluate](ISIC2018/ISIC2018_combined_aug_test_NASNetLarge_UNET.py) |
| ResNet50V2 | [Architecture](ISIC2018/ISIC2018_UNET_plus_ResNet50V2.py) | [Train](ISIC2018/ISIC2018_combined_aug_train_ResNet50V2_UNET.py) | [Evaluate](ISIC2018/ISIC2018_combined_aug_test_ResNet50V2_UNET.py) |

| Additional script | Purpose |
| :--- | :--- |
| [Dataset verification](ISIC2018/ISIC2018_Dataset_Verification.py) | Checks raw image and mask pairing, dimensions, binary values, duplicates and split integrity. |
| [Data augmentation](ISIC2018/ISIC2018_Data_Augmentation.py) | Prepares the official partitions and generates paired training augmentations with a manifest. |
| [Data loader](ISIC2018/ISIC2018_combined_aug_load.py) | Validates prepared data and provides batch generators. |
| [Fixed average ensemble](ISIC2018/ISIC2018_UNET_MultiEnsemble_Average_Evaluate.py) | Combines five trained branches and evaluates the fused probabilities. |
| [Joint ensemble model](ISIC2018/ISIC2018_UNET_MultiEnsemble_Joint_model.py) | Defines the ensemble, source model selection and checkpoint helpers. |
| [Joint ensemble training](ISIC2018/ISIC2018_combined_aug_train_UNET_MultiEnsemble_resumable.py) | Fine-tunes the joint ensemble and saves resumable checkpoints. |
| [Joint ensemble testing](ISIC2018/ISIC2018_combined_aug_test_UNET_MultiEnsemble.py) | Restores the joint checkpoint and evaluates the ensemble. |
| [Checkpoint inspection](ISIC2018/Check_ISIC2018_Checkpoint.py) | Inspects selected U-Net H5 checkpoints and optimizer state. |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/adeelajmal2468/UltraSynthUNet-A-Multi-Encoder-Ensemble-Network-for-Skin-Lesion-Segmentation.git
cd UltraSynthUNet-A-Multi-Encoder-Ensemble-Network-for-Skin-Lesion-Segmentation
```

### 2. Create a dedicated environment

The scripts use the TensorFlow 2.x Keras API, H5 models and TensorFlow SavedModel serialization. A recommended compatibility environment is Python 3.9 with TensorFlow 2.10 and Keras 2.10. The package versions in [requirements.txt](requirements.txt) are suggested compatibility pins, not an exported record of every package in the original training environment.

```bash
conda create -n ultrasynthunet python=3.9 -y
conda activate ultrasynthunet
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

| Dependency | Purpose |
| :--- | :--- |
| TensorFlow and Keras | Model construction, training, inference and checkpoint restoration |
| NumPy | Array operations and metric calculations |
| OpenCV (`opencv-python`) | Image loading, resizing and preprocessing |
| Pillow | Image and mask processing |
| Matplotlib | Training curves, segmentation previews and evaluation plots |
| h5py | H5 model and optimizer state inspection |

Other imports such as `pathlib`, `csv`, `json`, `hashlib`, `sqlite3`, `pickle` and `argparse` belong to the Python standard library.

### 3. Check the runtime

```bash
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

A CUDA compatible NVIDIA GPU is recommended, particularly for the ensemble. TensorFlow 2.10 is the last release with native Windows GPU support. For this configuration, install compatible CUDA 11.2 and cuDNN 8.1 libraries according to the [TensorFlow installation guide](https://www.tensorflow.org/install/pip). CPU execution is possible but considerably slower. A newer TensorFlow or Keras release may require changes to checkpoint and model loading code.

### 4. Configure local paths

The scripts retain the original Windows directory conventions. Before running any experiment, update the dataset and model paths to match the local machine. The primary defaults are `E:/HAM10000_seg` and `E:/ISIC2018_seg`. Search the selected scripts for `DATA_DIR`, `DATA_ROOT`, `DATASET_ROOT`, `ROOT`, `RESULTS_DIR`, `WEIGHTS_DIR`, `MODEL_PATHS` and `MODEL_CANDIDATES`, as well as the individual train, validation and test directory variables. The verification and augmentation scripts for ISIC2018 also accept `--root`.

Keep the output folders writable and ensure adequate storage for augmented images, model files, optimizer state and checkpoint history. The original datasets should remain separate from generated outputs.

## Dataset preparation

| Dataset | Source | Segmentation task |
| :--- | :--- | :--- |
| HAM10000 | [Images and metadata](https://doi.org/10.7910/DVN/DBW86T) · [Lesion masks](https://doi.org/10.7910/DVN/DBW86T/EGDUDF) | Binary lesion segmentation across seven diagnostic categories |
| ISIC2018 | [Official challenge data](https://challenge.isic-archive.com/data/#2018) | Task 1, lesion boundary segmentation |

The original image datasets are not included in the supplied code package. Obtain the datasets from their original sources and observe the corresponding data use conditions. The trained segmentation models and weights for HAM10000 and ISIC2018 are available separately on Zenodo at [10.5281/zenodo.24740509](https://doi.org/10.5281/zenodo.24740509).

The experimental training, validation and testing partition files for HAM10000 and ISIC2018 are publicly available through Zenodo at [10.5281/zenodo.24743219](https://doi.org/10.5281/zenodo.24743219).

The ImageNet initialization is downloaded automatically by Keras when required, unless it is already cached.

### HAM10000 preparation

Arrange the prepared image and mask pairs under the three partitions. The loader expects numeric class folders when using the supplied split convention.

```text
HAM10000_seg/
├── train/
│   ├── 0/
│   │   ├── Images/
│   │   └── Masks/
│   ├── 1/
│   └── ... 6/
├── validation/                      # Same class/Images and class/Masks layout
├── test/                            # Same class/Images and class/Masks layout
└── Weights/                         # Generated or downloaded model files
```

| Class folder | Diagnosis code | Class folder | Diagnosis code |
| :--- | :--- | :--- | :--- |
| 0 | akiec | 4 | mel |
| 1 | bcc | 5 | nv |
| 2 | bkl | 6 | vasc |
| 3 | df | | |

The loader matches JPEG images to PNG masks using the filename stem. For example, `ISIC_0024329.jpg` can be paired with `ISIC_0024329.png` or `ISIC_0024329_segmentation.png`. For augmented images, use matching stems such as `ISIC_0024329_aug_0.jpg` and `ISIC_0024329_aug_0.png`.

> **Important for reproduction:** `Data_augmentation.py` is a class specific utility with 48 generated variants per image in its current configuration. Its default output contains both images and masks in one directory, with mask names ending in `_mask_aug_N.png`. Arrange them in separate folders and normalize the mask names before loading. `Split.py` randomly partitions individual files from augmented folders without a fixed seed or lesion grouping. It does not guarantee that different images of the same lesion or augmented variants of the same source stay in one partition. For exact study reproduction, use the original split lists rather than rerunning this utility. For a new leakage controlled experiment, partition by lesion identifier before augmentation and apply augmentation only to training images.

After configuring the data loader, run the following from the repository root:

```bash
cd HAM10000
python HAM10000_combined_aug_load.py
python HAM10000_combined_aug_sanity_check.py
cd ..
```

### ISIC2018 preparation

Use the official Task 1 training, validation and test partitions. Extract the original files using the folder names below. Images use the form `ISIC_XXXXXXX.jpg` and corresponding masks use `ISIC_XXXXXXX_segmentation.png`.

```text
ISIC2018_seg/
├── ISIC2018_Task1-2_Training_Input/
├── ISIC2018_Task1_Training_GroundTruth/
├── ISIC2018_Task1-2_Validation_Input/
├── ISIC2018_Task1_Validation_GroundTruth/
├── ISIC2018_Task1-2_Test_Input/
└── ISIC2018_Task1_Test_GroundTruth/
```

Run verification, offline preparation and loader validation in sequence. The examples use the default Windows dataset path. Replace it with the local path if necessary.

```bash
cd ISIC2018
python ISIC2018_Dataset_Verification.py --root "E:/ISIC2018_seg"
python ISIC2018_Data_Augmentation.py --root "E:/ISIC2018_seg"
python ISIC2018_combined_aug_load.py --full-check
cd ..
```

If augmentation is interrupted, rerun the same preparation command with `--resume`. The script uses seed 42 and generates 11 additional versions of each training pair. Validation and test pairs are resized without additional augmentation.

| Partition | Original pairs | Prepared pairs |
| :--- | ---: | ---: |
| Training | 2,594 | 31,128 |
| Validation | 100 | 100 |
| Test | 1,000 | 1,000 |
| Total | 3,694 | 32,228 |

The resulting directory contains the following artifacts:

```text
Dataset_Prepared/
├── train/
│   ├── Images/
│   └── Masks/
├── validation/
│   ├── Images/
│   └── Masks/
├── test/
│   ├── Images/
│   └── Masks/
├── augmentation_config.json
├── augmentation_manifest.csv
├── augmentation_progress.sqlite3
└── augmentation_summary.json
```

Retain the manifest and completion summary. The loader verifies their integrity and checks the expected file counts and source identifiers before constructing the generators. The optional full check also verifies file checksums and decoded pixels. If `--output` is used to change the prepared directory, update `DATA_DIR` in the loader accordingly.

### Input preprocessing

Both loaders prepare RGB images at 224 × 224 with pixel values scaled to [0, 1]. Masks are single channel binary arrays with values of 0 or 1. Images are resized with linear interpolation when needed and masks with nearest neighbour interpolation. The mask threshold is 128 for 8 bit masks, while masks already encoded as 0 and 1 are handled directly. The segmentation probability threshold is 0.5. These two thresholds have different purposes.

## Training

Training is organized into independent models and an optional joint ensemble stage. The scripts use Adamax and binary cross entropy. The baseline and individual branch configurations use a learning rate of 0.001. The joint fine-tuning scripts use 0.0001.

| Configuration | Individual models | HAM10000 joint | ISIC2018 joint |
| :--- | :--- | :--- | :--- |
| Input size | 224 × 224 × 3 | 224 × 224 × 3 | 224 × 224 × 3 |
| Output size | 224 × 224 × 1 | 224 × 224 × 1 | 224 × 224 × 1 |
| Batch size | 6 | 2 | 6 |
| Target epochs | 100 | 100 | 100 |
| Optimizer | Adamax | Adamax | Adamax |
| Learning rate | 0.001 | 0.0001 | 0.0001 |
| Loss | Binary cross entropy | Binary cross entropy | Binary cross entropy |

The current training scripts use a reduced training epoch defined by `len(train_generator) // 6` or the equivalent `TRAIN_STEPS_DIVISOR = 6`. The actual executed step count, rather than a full pass through all augmented pairs, must be used when documenting training and comparing checkpoint optimizer iterations. These settings describe this code release and should be kept consistent with the experiment being reproduced.

### Stage 1. Train the individual models

Train the conventional U-Net if baseline results are required. Train all five encoder based branches before running either ensemble workflow. The individual model builders use frozen ImageNet encoders and trainable decoders.

**HAM10000** (from the repository root):

```bash
cd HAM10000
python HAM10000_combined_aug_train_UNET.py
python HAM10000_combined_aug_train_UNET_plus_DenseNet121.py
python HAM10000_combined_aug_train_UNET_plus_DenseNet169.py
python HAM10000_combined_aug_train_UNET_plus_DenseNet201.py
python HAM10000_combined_aug_train_UNET_plus_NasNetLarge.py
python HAM10000_combined_aug_train_UNET_plus_ResNet50v2.py
cd ..
```

**ISIC2018** (from the repository root):

```bash
cd ISIC2018
python ISIC2018_combined_aug_train_UNET.py
python ISIC2018_combined_aug_train_DenseNet121_UNET.py
python ISIC2018_combined_aug_train_DenseNet169_UNET.py
python ISIC2018_combined_aug_train_DenseNet201_UNET.py
python ISIC2018_combined_aug_train_NASNetLarge_UNET.py
python ISIC2018_combined_aug_train_ResNet50V2_UNET.py
cd ..
```

Run these commands sequentially rather than launching all models on the same GPU. To evaluate the available trained models or construct an ensemble using compatible trained branches, download the [trained model archive](https://doi.org/10.5281/zenodo.24740509). Individual branch training can be skipped when the required compatible models are available.

### Stage 2. Configure the branch model files

Download the required HAM10000 or ISIC2018 model files from the [Zenodo trained model archive](https://doi.org/10.5281/zenodo.24740509). Extract the downloaded archives where applicable and preserve the model filenames and directory structure. Select the model files corresponding to the intended dataset, architecture and experimental configuration.

The scripts load complete Keras H5 models, not weight only H5 files. Check the source selection before building the ensemble. Each source model must accept a 224 × 224 RGB input and return a single channel sigmoid probability map.

| Model files | HAM10000 defaults | ISIC2018 defaults |
| :--- | :--- | :--- |
| Baseline outputs | `Weights/` | `Weights/` |
| Individual branch training outputs | `Weights/<encoder>/` | `Weights_<encoder>_UNET/` |
| Individual test model lookup | `Weights/` | `Weights/` |
| Ensemble source lookup | `Weights/<encoder>/` with candidate fallbacks | `Weights/` |

**Path alignment is required.** Either copy the intended complete H5 models into the directories used by the evaluation and ensemble scripts or update their path constants to reference the actual training output folders. Preserve the distinction between `*_best.h5` (validation loss selected) and `*.h5` (final epoch). HAM10000 source candidate lists generally prefer the validation best model in encoder subfolders, while ISIC2018 ensemble scripts default to final models. The NASNetLarge filename in HAM10000 may use `NasNetLarge`. Match the actual names and case, especially on Linux.

### Stage 3. Construct the ensemble

#### Option A. Fixed probability averaging

The fixed ensemble combines the five independently trained probability maps. It does not update the trained model parameters.

```bash
cd HAM10000
python HAM10000_UNET_MultiEnsemble_Fixed_Average.py --split test --batch-size 2
cd ../ISIC2018
python ISIC2018_UNET_MultiEnsemble_Average_Evaluate.py --final --split test --batch-size 2
cd ..
```

Use `--split validation` for validation based analysis. ISIC2018 also supports `--best` for selecting validation best models. Both scripts provide an option to export a combined H5 model. For HAM10000, add `--save-combined-h5` if a combined model is needed. The ISIC2018 script also supports `--no-save-combined-h5` to disable export if memory or storage is limited.

#### Option B. Joint decoder fine-tuning

The joint ensemble is initialized from the five trained branches. The averaging operation remains fixed and the fused binary cross entropy objective updates the trainable decoder layers while the encoders remain frozen.

```bash
cd HAM10000
python HAM10000_combined_aug_train_UNET_MultiEnsemble_resumable.py
cd ../ISIC2018
python ISIC2018_combined_aug_train_UNET_MultiEnsemble_resumable.py
cd ..
```

The ISIC2018 joint training script supports `--cpu` when GPU memory is insufficient. This is slower than GPU training. The scripts save TensorFlow checkpoint state and can export a complete inference SavedModel. In the HAM10000 joint script, the trainable layer filter matches `decoder*` and `binary_segmentation_mask`. The DenseNet121 model uses a different final layer name, `binary_mask`, which is not included in that filter. The ISIC2018 joint model explicitly includes both head names. Preserve this distinction when reproducing the supplied code.

### Resume interrupted training

Run the same training command again with the same paths and configuration. The training scripts recover completed epoch checkpoints and reconcile training logs. Individual models use H5 checkpoints, while joint training uses TensorFlow checkpoint directories containing model and optimizer state. The `EPOCHS` setting is the total target, not the number of additional epochs.

Retain the checkpoints, CSV logs, run configuration files where generated and source model manifests. Do not start two training processes in the same output directory. To start an independent experiment, use a clean output directory rather than mixing checkpoints and logs. Check the selected source models and optimizer iteration count before resuming.

## Evaluation

Evaluation scripts load trained models and calculate segmentation metrics without retraining. Download the required models from the [trained model archive](https://doi.org/10.5281/zenodo.24740509) and use the corresponding [experimental data splits](https://doi.org/10.5281/zenodo.24743219). Configure the local model and dataset paths as described above. Run the individual testing script linked in the [code directory](#code-directory) for each required model. For example:

```bash
cd HAM10000
python HAM10000_combined_aug_test_UNET.py
python HAM10000_combined_aug_test_UNET_plus_DenseNet121.py
cd ../ISIC2018
python ISIC2018_combined_aug_test_UNET.py --batch-size 2
python ISIC2018_combined_aug_test_DenseNet121_UNET.py --batch-size 2
cd ..
```

The individual testing scripts prefer validation best H5 models and fall back to final models where implemented. ISIC2018 individual testing supports `--final` and `--native-resolution`. Do not select a checkpoint based on its test score.

### Evaluate the joint ensemble

For HAM10000, align `MODEL_PATH` in the testing script with the training export at `Weights/UltraSynthUNet_Joint/HAM10000_UltraSynthUNetJoint_SavedModel`. The default testing script currently expects the SavedModel directly under `Weights/`. The optional verification script checks the model before evaluation.

```bash
cd HAM10000
python Verify_Model.py
python HAM10000_combined_aug_test_UNET_MultiEnsemble_Joint.py
cd ../ISIC2018
python ISIC2018_combined_aug_test_UNET_MultiEnsemble.py --final --batch-size 2
cd ..
```

The ISIC2018 joint testing script can also restore the validation best checkpoint using `--best`, evaluate at native mask resolution using `--native-resolution` or run inference on the CPU using `--cpu`. It reconstructs the ensemble using the source models and joint checkpoint state. Retain both for this evaluation route.

### Evaluation metrics

| Metric | Interpretation |
| :--- | :--- |
| Pixel accuracy | Proportion of correctly classified pixels |
| Precision | Proportion of predicted lesion pixels that belong to the lesion |
| Recall | Proportion of ground truth lesion pixels correctly identified |
| Dice coefficient (F1) | Overlap between the predicted and ground truth masks |
| Intersection over Union (IoU) | Intersection divided by the union of predicted and ground truth lesion pixels |
| Thresholded Jaccard (ISIC2018) | Per image Jaccard set to zero when the unthresholded value is below 0.65, then averaged |

The scripts distinguish image averaged overlap measures from global metrics computed using aggregate pixel counts. These values need not be identical. The standard output resolution is 224 × 224. The ISIC2018 scripts additionally support native resolution evaluation where indicated. Fixed threshold IoU, global IoU and thresholded Jaccard should not be reported interchangeably or directly compared with results obtained under different evaluation protocols.

### Generated results

Depending on the selected script, evaluation outputs include overall metric summaries in JSON and CSV, per image metrics, per class summaries for HAM10000, segmentation previews and metric plots. Selected ISIC2018 scripts also export native resolution results and image order files. Training outputs include best and final models, epoch checkpoints, training logs and plots. The output directories are defined in the relevant scripts.

## Reproducibility

The following steps help maintain a consistent experimental setup:

- Use the exact dataset partition lists for the study and preserve image and mask identifiers.
- Keep source images and their augmented versions within the same partition. Use lesion level grouping for HAM10000 when creating a new split.
- Record the Python, TensorFlow, CUDA, cuDNN and package versions, together with the GPU model.
- Record the seed, input resolution, batch size, executed training steps, optimizer, learning rate and checkpoint selection for every run. ISIC2018 preparation and training use seed 42 in the supplied scripts. A seed alone does not ensure identical GPU execution.
- Retain the original source model paths or manifests, training histories and evaluation output files.
- Use the same mask threshold, probability threshold, evaluation resolution and metric aggregation as the intended experiment.

### Experimental data splits

The training, validation and testing partition files for HAM10000 and ISIC2018 are archived separately on Zenodo to support experimental transparency and reproducibility.

[Download Experimental Data Splits](https://doi.org/10.5281/zenodo.24743219)

The archive contains six CSV files documenting the recorded partition membership and corresponding image and segmentation mask filenames. The HAM10000 files additionally include diagnostic categories and numerical class identifiers.

Original and augmented image filenames are preserved as recorded in the prepared datasets. The accompanying archive documentation describes the partition statistics, filename conventions and limitations. The HAM10000 partitions contain shared source image identifiers across splits, which should be considered when interpreting evaluation results. The CSV files alone do not establish lesion level independence or allow exact regeneration of augmented image content.

### Trained segmentation models and weights

The trained segmentation models and weights for HAM10000 and ISIC2018 are archived separately on Zenodo to facilitate model evaluation without repeating the complete training procedure.

[Download Trained Models and Weights](https://doi.org/10.5281/zenodo.24740509)

Select the required files according to the dataset, architecture, input resolution and training configuration. Follow the model loading and path configuration instructions in the [training](#training) and [evaluation](#evaluation) sections. Complete Keras models, weight only files and TensorFlow checkpoints require compatible loading procedures. For checkpoint based ensemble restoration, retain the required source models and checkpoint files together.

### Scope of the archived implementation

The supplied scripts implement the 224 × 224 binary cross entropy workflow. Experimental data splits and trained segmentation models are available through their separate Zenodo records. Additional manuscript experiment implementations and result tables are not present in this code package. Reproduction of every reported experiment requires the corresponding model files, configurations, preprocessing information and evaluation procedures.

### Common issues

| Issue | Suggested check |
| :--- | :--- |
| Dataset or mask not found | Confirm the root directory, folder hierarchy, image and mask filename stems and filename case. |
| Prepared ISIC2018 data rejected | Complete augmentation and retain the manifest and completion summary. Run the loader full check. |
| H5 or SavedModel cannot be loaded | Check the complete model format, custom metric definitions and TensorFlow/Keras compatibility. |
| Ensemble source missing | Align `MODEL_CANDIDATES` or `MODEL_PATHS` with the actual branch model locations. |
| GPU memory exhausted | Reduce the batch size if supported, use sequential branch evaluation or the ISIC2018 CPU option. A changed batch size changes the training configuration, so use a separate run directory. |
| Resume checkpoint rejected | Check optimizer state, completed epochs, source models and the training step count. Do not silently discard a valid optimizer state. |

## Software availability

The source code and accompanying documentation for UltraSynthUNet are archived on Zenodo. The archived software can be accessed and downloaded using the following permanent DOI.

**Zenodo:** [10.5281/zenodo.24739991](https://doi.org/10.5281/zenodo.24739991)

## Data and model availability

The original datasets can be obtained from their official sources listed in the dataset preparation section. The pretrained encoder initialization is provided through Keras Applications.

| Resource | Availability |
| :--- | :--- |
| Source code and documentation | [Zenodo DOI: 10.5281/zenodo.24739991](https://doi.org/10.5281/zenodo.24739991) |
| Experimental data splits for HAM10000 and ISIC2018 | [Zenodo DOI: 10.5281/zenodo.24743219](https://doi.org/10.5281/zenodo.24743219) |
| Trained segmentation models and weights for HAM10000 and ISIC2018 | [Zenodo DOI: 10.5281/zenodo.24740509](https://doi.org/10.5281/zenodo.24740509) |

The data split archive contains the six training, validation and testing CSV files. The trained model archive provides the released segmentation models and weights for both datasets. The original images and segmentation masks are not redistributed as part of the data split archive. The three Zenodo records are complementary resources and can be downloaded separately.

## Citation and acknowledgements

If this implementation, the associated partition files or the trained segmentation models are used in research, please cite the relevant Zenodo records and the corresponding research article once its bibliographic details are available.

**Software:** *UltraSynthUNet: A Multi-Encoder Ensemble Network for Skin Lesion Segmentation*. Zenodo. [https://doi.org/10.5281/zenodo.24739991](https://doi.org/10.5281/zenodo.24739991).

**Experimental data splits:** UltraSynthUNet, experimental data splits for HAM10000 and ISIC2018. Zenodo. [https://doi.org/10.5281/zenodo.24743219](https://doi.org/10.5281/zenodo.24743219).

**Trained segmentation models and weights:** UltraSynthUNet, trained segmentation models and model weights for HAM10000 and ISIC2018. Zenodo. [https://doi.org/10.5281/zenodo.24740509](https://doi.org/10.5281/zenodo.24740509).

Please also cite the original dataset publications and comply with their respective usage terms:

- Tschandl, P., Rosendahl, C. and Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161 (2018). [DOI](https://doi.org/10.1038/sdata.2018.161).
- HAM10000 lesion segmentation masks. See the [dataset authors' citation instructions](https://github.com/ptschandl/HAM10000_dataset) for the mask annotations.
- Codella et al. Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC). [arXiv:1902.03368](https://arxiv.org/abs/1902.03368).

## License and research use

No explicit software license is included in the current code archive. Dataset licenses and third party model terms remain applicable. This implementation is intended for research and experimental evaluation. It is not a validated clinical diagnostic tool.

For questions about the implementation or reproducibility, please use the [GitHub Issues](https://github.com/adeelajmal2468/UltraSynthUNet-A-Multi-Encoder-Ensemble-Network-for-Skin-Lesion-Segmentation/issues) section.

---

<div align="center">

**UltraSynthUNet | Skin Lesion Segmentation Research**

</div>
