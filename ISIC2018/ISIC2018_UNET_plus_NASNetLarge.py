

import tensorflow as tf
from tensorflow.keras.applications import NASNetLarge
from tensorflow.keras.layers import (
    Input, Rescaling, Conv2D, Conv2DTranspose,
    Concatenate, Dropout, Resizing,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adamax

# Keep exactly the same metric functions as the original binary U-Net.
from ISIC2018_UNET_model import binary_iou, dice_coefficient


def _get_feature(backbone, layer_name):
    """Retrieve a stable, named NASNet feature map for a skip connection."""
    try:
        feature = backbone.get_layer(layer_name).output
    except ValueError as exc:
        raise ValueError(
            "Cannot find NASNetLarge layer {!r}. Inspect NASNetLarge "
            "layer names in your TensorFlow/Keras version.".format(layer_name)
        ) from exc
    if len(feature.shape) != 4:
        raise ValueError("Skip layer {} is not a 4-D feature map".format(layer_name))
    return feature


def _double_conv(x, filters, name, dropout_rate=0.0):
    """Same U-Net-style two 3x3 convolution operations per decoder stage."""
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
    """Construct a compiled NASNetLarge + binary U-Net segmentation model.

    encoder_weights='imagenet' uses pretrained weights; None trains from scratch.
    freeze_encoder=True initially trains the decoder while keeping pretrained
    NASNetLarge weights frozen (useful for the previous encoder comparisons).
    """
    if tuple(input_size) != (224, 224, 3):
        raise ValueError("Expected input_size=(224, 224, 3).")
    if num_classes != 1:
        raise ValueError("Binary lesion segmentation requires num_classes=1.")

    inputs = Input(shape=input_size, name="rgb_image_0_to_1")

    # Loader already returns RGB / 255. NASNet expects pixels in [-1, 1].
    # Rescaling is part of the saved model and is H5-serializable.
    preprocessed = Rescaling(
        scale=2.0, offset=-1.0, name="nasnetlarge_imagenet_preprocessing"
    )(inputs)

    backbone = NASNetLarge(
        include_top=False,
        input_tensor=preprocessed,
        weights=encoder_weights,
    )
    backbone.trainable = not freeze_encoder

    # Named skip maps are from progressively coarser NASNetLarge stages:
    # stem_bn1 (about 111x111 on 224 input), reduction_concat_stem_1
    # (about 56x56), normal_concat_5 (~28x28), normal_concat_11 (~14x14).
    # The encoder output is approximately 7x7.
    skip_names = (
        "normal_concat_11",         # highest-level skip
        "normal_concat_5",
        "reduction_concat_stem_1",
        "stem_bn1",                 # finest available encoder skip
    )
    skips = [_get_feature(backbone, name) for name in skip_names]
    x = backbone.output

    # Decode in the style used for the DenseNet121/169/201 U-Net models.
    # The spatial resolution of NASNet skip tensors can be odd (e.g. 111),
    # so resize after each upsampling when a skip is not an exact match.
    for stage, (filters, skip) in enumerate(
        zip((256, 128, 64, 32), skips), start=1
    ):
        x = Conv2DTranspose(
            filters, (2, 2), strides=(2, 2), padding="same",
            name="decoder{}_up".format(stage),
        )(x)

        target_height = skip.shape[1]
        target_width = skip.shape[2]
        if target_height is None or target_width is None:
            raise ValueError("Skip feature size must be known for 224x224 input.")
        if (x.shape[1], x.shape[2]) != (target_height, target_width):
            x = Resizing(
                int(target_height), int(target_width),
                interpolation="bilinear",
                name="decoder{}_align".format(stage),
            )(x)

        x = Concatenate(axis=-1, name="decoder{}_skip".format(stage))(
            [x, skip]
        )
        x = _double_conv(
            x, filters, name="decoder{}".format(stage),
            dropout_rate=0.1 if filters > 64 else 0.2,
        )

    # NASNet's finest skip is not always exactly 112x112 for a 224 input.
    # Add a true final full-resolution decoder stage rather than resizing
    # low-resolution class probabilities as in the original script.
    x = Conv2DTranspose(
        32, (2, 2), strides=(2, 2), padding="same", name="decoder5_up"
    )(x)
    if (x.shape[1], x.shape[2]) != (224, 224):
        x = Resizing(
            224, 224, interpolation="bilinear", name="decoder5_align"
        )(x)
    x = _double_conv(x, 32, name="decoder5", dropout_rate=0.2)

    outputs = Conv2D(
        1, (1, 1), activation="sigmoid", name="binary_segmentation_mask"
    )(x)

    model = Model(
        inputs=inputs, outputs=outputs, name="NASNetLarge_Binary_UNet"
    )
    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError("Wrong model input shape: {}".format(model.input_shape))
    if tuple(model.output_shape[1:]) != (224, 224, 1):
        raise ValueError("Wrong model output shape: {}".format(model.output_shape))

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


def build_nasnet_large_segmentation_model(input_shape=(224, 224, 3),
                                           num_classes=1, **kwargs):
    """Compatibility with the function name in the originally uploaded model."""
    return unet_model(input_size=input_shape, num_classes=num_classes, **kwargs)


if __name__ == "__main__":
    model = unet_model(input_size=(224, 224, 3), num_classes=1)
    print("Model name:", model.name)
    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)
    model.summary()
