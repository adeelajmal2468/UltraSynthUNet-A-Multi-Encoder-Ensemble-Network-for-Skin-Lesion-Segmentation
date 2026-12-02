"""DenseNet169 + U-Net for binary ISIC2018 segmentation (TensorFlow 2.10).
Architecture preserved from the corrected HAM10000 DenseNet169 model.
The data loader supplies RGB float32 [0,1] images and binary masks.
"""
import tensorflow as tf
from tensorflow.keras.applications import DenseNet169
from tensorflow.keras.layers import (
    Input, Normalization, Conv2D, Conv2DTranspose,
    Concatenate, Dropout,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adamax

# Reuse the exact segmentation metrics from the existing U-Net model.
from ISIC2018_UNET_model import binary_iou, dice_coefficient


def _get_skip_output(backbone, candidates):
    """Support DenseNet layer-name variations between Keras versions."""
    for layer_name in candidates:
        try:
            return backbone.get_layer(layer_name).output
        except ValueError:
            pass
    raise ValueError(
        "Could not find a DenseNet169 skip layer from {}. "
        "Inspect [layer.name for layer in backbone.layers].".format(candidates)
    )


def _conv_block(x, filters, block_name, dropout_rate=None):
    """Two 3x3 U-Net convolutions, with optional dropout between them."""
    x = Conv2D(
        filters, 3, activation="relu", padding="same",
        kernel_initializer="he_normal", name=block_name + "_conv1"
    )(x)
    if dropout_rate is not None and dropout_rate > 0:
        x = Dropout(dropout_rate, name=block_name + "_dropout")(x)
    x = Conv2D(
        filters, 3, activation="relu", padding="same",
        kernel_initializer="he_normal", name=block_name + "_conv2"
    )(x)
    return x


def unet_model(
    input_size=(224, 224, 3),
    num_classes=1,
    encoder_weights="imagenet",
    freeze_encoder=True,
):
    """Return compiled DenseNet169 + binary U-Net model.

    The preprocessing assumes the original data loader outputs RGB [0, 1].
    encoder_weights can be 'imagenet' (pretrained) or None (scratch).
    """
    if tuple(input_size) != (224, 224, 3):
        raise ValueError("Expected input_size=(224, 224, 3).")
    if num_classes != 1:
        raise ValueError("Binary segmentation requires num_classes=1.")

    inputs = Input(shape=input_size, name="rgb_image_0_to_1")

    # DenseNet ImageNet weights use torch-style preprocessing:
    # (RGB/255 - ImageNet_mean) / ImageNet_std. The loader already gives
    # RGB/255, so only channel-wise mean/std normalization is necessary.
    # Built-in Normalization is serializable in .h5 checkpoints (no Lambda).
    normalized = Normalization(
        axis=-1,
        mean=[0.485, 0.456, 0.406],
        variance=[0.229**2, 0.224**2, 0.225**2],
        name="densenet169_imagenet_normalization",
    )(inputs)

    backbone = DenseNet169(
        include_top=False,
        weights=encoder_weights,
        input_tensor=normalized,
    )
    backbone.trainable = not freeze_encoder

    # Spatial shapes, with 224x224 inputs:
    # 112x112, 56x56, 28x28, 14x14; bridge is 7x7.
    skip_names = [
        ("conv1/relu", "conv1_relu"),
        ("pool2_relu",),
        ("pool3_relu",),
        ("pool4_relu",),
    ]
    skips = [_get_skip_output(backbone, names) for names in skip_names]
    x = backbone.output

    # Keep the same 4 decoder filter sizes as the supplied DenseNet169 code.
    # Upsampling directly matches each respective DenseNet skip resolution.
    for stage, (filters, skip) in enumerate(
        zip((256, 128, 64, 32), reversed(skips)), start=1
    ):
        x = Conv2DTranspose(
            filters, 2, strides=2, padding="same",
            name="decoder{}_up".format(stage),
        )(x)
        if x.shape[1:3] != skip.shape[1:3]:
            raise ValueError(
                "Decoder stage {} spatial shape {} does not match skip {}".format(
                    stage, x.shape[1:3], skip.shape[1:3]
                )
            )
        x = Concatenate(axis=-1, name="decoder{}_skip".format(stage))(
            [x, skip]
        )
        x = _conv_block(
            x, filters, "decoder{}".format(stage),
            dropout_rate=0.1 if filters > 64 else 0.2,
        )

    # The original DenseNet169 code stopped at 112x112 and resized its mask.
    # Add a true fifth upsampling/convolution stage for a 224x224 output.
    # No 224x224 skip exists inside the DenseNet169 backbone.
    x = Conv2DTranspose(
        32, 2, strides=2, padding="same", name="decoder5_up"
    )(x)
    x = _conv_block(x, 32, "decoder5", dropout_rate=0.2)

    outputs = Conv2D(
        1, 1, activation="sigmoid", name="binary_segmentation_mask"
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="DenseNet169_Binary_UNet")
    if model.output_shape[1:] != (224, 224, 1):
        raise ValueError("Unexpected output shape: {}".format(model.output_shape))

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


def unet_dense(IMG_HEIGHT=224, IMG_WIDTH=224, IMG_CHANNELS=3,
               num_classes=1, encoder_weights="imagenet",
               freeze_encoder=True):
    """Backwards-compatible interface for the originally uploaded function."""
    return unet_model(
        input_size=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
        num_classes=num_classes,
        encoder_weights=encoder_weights,
        freeze_encoder=freeze_encoder,
    )


if __name__ == "__main__":
    model = unet_model(input_size=(224, 224, 3), num_classes=1)
    model.summary()
    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)
