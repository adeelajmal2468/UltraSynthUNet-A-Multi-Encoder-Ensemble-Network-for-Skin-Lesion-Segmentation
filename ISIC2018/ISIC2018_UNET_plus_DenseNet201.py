"""DenseNet201 encoder + U-Net-style decoder for ISIC2018 binary segmentation.

Compatible with ISIC2018_combined_aug_load.py, which produces:
    images: RGB float32 [0, 1], (batch, 224, 224, 3)
    masks:  binary float32,     (batch, 224, 224, 1)

The DenseNet encoder is ImageNet pretrained and frozen by default.
Its ImageNet normalization is included INSIDE the model so the existing
loader must NOT normalize inputs a second time.
"""

import tensorflow as tf
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras.layers import (
    Input,
    Normalization,
    Conv2D,
    Conv2DTranspose,
    Concatenate,
    Dropout,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adamax

# Match the *exact* metric functions used by the original binary U-Net.
from ISIC2018_UNET_model import binary_iou, dice_coefficient


def _get_skip_output(backbone, candidates):
    """Handle a common Keras layer-name variation for the first skip."""
    for layer_name in candidates:
        try:
            return backbone.get_layer(layer_name).output
        except ValueError:
            pass
    raise ValueError(
        "DenseNet201 skip connection layer not found: {}. "
        "Inspect backbone.layers for your TensorFlow/Keras version."
        .format(candidates)
    )


def _conv_block(x, filters, name, dropout_rate=0.0):
    """U-Net-style decoder block: two 3x3 convolutions, optional dropout."""
    x = Conv2D(
        filters, (3, 3), activation="relu", padding="same",
        kernel_initializer="he_normal", name=name + "_conv1",
    )(x)
    if dropout_rate > 0:
        x = Dropout(dropout_rate, name=name + "_dropout")(x)
    x = Conv2D(
        filters, (3, 3), activation="relu", padding="same",
        kernel_initializer="he_normal", name=name + "_conv2",
    )(x)
    return x


def unet_model(
    input_size=(224, 224, 3),
    num_classes=1,
    encoder_weights="imagenet",
    freeze_encoder=True,
):
    """Build and compile a binary DenseNet201 U-Net segmentation model.

    Args:
        input_size: fixed RGB input shape (224,224,3).
        num_classes: must be 1 for binary lesion segmentation.
        encoder_weights: 'imagenet' for pretrained weights, or None.
        freeze_encoder: True freezes DenseNet201 during decoder training.

    Returns:
        Compiled tf.keras.Model with output shape (None,224,224,1).
    """
    if tuple(input_size) != (224, 224, 3):
        raise ValueError("This model expects input_size=(224, 224, 3).")
    if num_classes != 1:
        raise ValueError("Binary lesion segmentation requires num_classes=1.")

    inputs = Input(shape=input_size, name="rgb_image_0_to_1")

    # The loader gives RGB floats in [0,1]. DenseNet ImageNet weights expect
    # the 'torch' channel normalization (x - mean) / std, applied to [0,1].
    # Normalization avoids a Lambda, so full-model H5 saving is supported.
    normalized = Normalization(
        axis=-1,
        mean=[0.485, 0.456, 0.406],
        variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
        name="densenet201_imagenet_normalization",
    )(inputs)

    backbone = DenseNet201(
        include_top=False,
        weights=encoder_weights,
        input_tensor=normalized,
    )
    backbone.trainable = not freeze_encoder

    # DenseNet201 spatial sizes for 224x224 RGB:
    # 112x112 (conv1/relu), 56x56, 28x28, 14x14; bridge: 7x7.
    skip_layer_names = [
        ("conv1/relu", "conv1_relu"),
        ("pool2_relu",),
        ("pool3_relu",),
        ("pool4_relu",),
    ]
    skips = [_get_skip_output(backbone, names) for names in skip_layer_names]
    x = backbone.output

    # Decode: 7->14->28->56->112. Match spatial sizes, skip connections,
    # and double-conv blocks as in the supplied DenseNet121/169 variants.
    for stage, (filters, skip) in enumerate(
        zip((256, 128, 64, 32), reversed(skips)), start=1
    ):
        x = Conv2DTranspose(
            filters, (2, 2), strides=(2, 2), padding="same",
            name="decoder{}_up".format(stage),
        )(x)
        if tuple(x.shape[1:3]) != tuple(skip.shape[1:3]):
            raise ValueError(
                "Skip shape mismatch at decoder stage {}: {} vs {}".format(
                    stage, x.shape[1:3], skip.shape[1:3]
                )
            )
        x = Concatenate(axis=-1, name="decoder{}_skip".format(stage))(
            [x, skip]
        )
        x = _conv_block(
            x, filters, name="decoder{}".format(stage),
            dropout_rate=0.1 if filters > 64 else 0.2,
        )

    # IMPORTANT: the original model ended at 112x112 and resized its mask.
    # Instead, decode at full 224x224 resolution before prediction.
    x = Conv2DTranspose(
        32, (2, 2), strides=(2, 2), padding="same", name="decoder5_up"
    )(x)
    x = _conv_block(x, 32, name="decoder5", dropout_rate=0.2)

    outputs = Conv2D(
        1, (1, 1), activation="sigmoid", name="binary_segmentation_mask"
    )(x)

    model = Model(
        inputs=inputs, outputs=outputs, name="DenseNet201_Binary_UNet"
    )
    if tuple(model.output_shape[1:]) != (224, 224, 1):
        raise ValueError("Unexpected model output shape: {}".format(model.output_shape))

    model.compile(
        optimizer=Adamax(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            binary_iou,
            dice_coefficient,
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def unet_dense(
    IMG_HEIGHT=224, IMG_WIDTH=224, IMG_CHANNELS=3,
    num_classes=1, encoder_weights="imagenet", freeze_encoder=True,
):
    """Support the original function interface and name."""
    return unet_model(
        input_size=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
        num_classes=num_classes,
        encoder_weights=encoder_weights,
        freeze_encoder=freeze_encoder,
    )


if __name__ == "__main__":
    model = unet_model(input_size=(224, 224, 3), num_classes=1)
    model.summary()
    print("Model name:", model.name)
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
