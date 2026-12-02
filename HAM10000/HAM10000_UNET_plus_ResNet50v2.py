
import tensorflow as tf
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.layers import (
    Input, Rescaling, Conv2D, Conv2DTranspose, Concatenate, Dropout
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adamax

# Import exactly the same definitions as the existing U-Net.
from HAM10000_UNET_model import binary_iou, dice_coefficient


def _skip_feature(backbone, preferred_name, expected_size):
    """Select a ResNet50V2 feature map and validate its spatial dimensions.

    ResNetV2 downsampling can occur at the end of a residual stage, so layers
    ending in '_out' are not always the spatial size needed for a U-Net skip.
    The named preactivation features below are chosen before downsampling.
    """
    try:
        layer = backbone.get_layer(preferred_name)
    except ValueError as exc:
        raise ValueError(
            "Missing ResNet50V2 skip layer {!r}. Inspect layer names for "
            "your TensorFlow version.".format(preferred_name)
        ) from exc

    feature = layer.output
    spatial = tuple(feature.shape[1:3])
    if spatial != (expected_size, expected_size):
        raise ValueError(
            "Skip layer {!r} has size {}, expected {}x{}. Check your "
            "TensorFlow/Keras ResNet50V2 architecture.".format(
                preferred_name, spatial, expected_size, expected_size
            )
        )
    return feature


def _decoder_block(x, filters, name, dropout_rate=0.0):
    """U-Net-style decoder: two 3x3 convolutions and optional dropout."""
    x = Conv2D(
        filters, (3, 3), activation="relu", padding="same",
        kernel_initializer="he_normal", name=name + "_conv1"
    )(x)
    if dropout_rate:
        x = Dropout(dropout_rate, name=name + "_dropout")(x)
    x = Conv2D(
        filters, (3, 3), activation="relu", padding="same",
        kernel_initializer="he_normal", name=name + "_conv2"
    )(x)
    return x


def unet_model(
    input_size=(224, 224, 3),
    num_classes=1,
    encoder_weights="imagenet",
    freeze_encoder=True,
):
    """Build the compiled ResNet50V2 + binary U-Net model.

    encoder_weights='imagenet' loads pretrained features; None builds from
    scratch. The encoder is frozen by default, like earlier DenseNet runs.
    """
    if tuple(input_size) != (224, 224, 3):
        raise ValueError("Expected input_size=(224, 224, 3).")
    if num_classes != 1:
        raise ValueError("Binary segmentation requires num_classes=1.")

    # The loader already scales RGB images to [0, 1]. ResNet50V2 expects
    # ImageNet-style [-1, 1], so preprocessing is part of this model.
    inputs = Input(shape=input_size, name="rgb_image_0_to_1")
    preprocessed = Rescaling(
        scale=2.0, offset=-1.0, name="resnet50v2_imagenet_preprocessing"
    )(inputs)

    backbone = ResNet50V2(
        include_top=False,
        weights=encoder_weights,
        input_tensor=preprocessed,
    )
    backbone.trainable = not freeze_encoder

    # At input 224x224: bridge 7x7, skips 14x14, 28x28, 56x56, 112x112.
    # Use pre-downsampling features, not arbitrary numbered layers.
    skips = [
        _skip_feature(backbone, "conv4_block6_1_relu", 14),
        _skip_feature(backbone, "conv3_block4_1_relu", 28),
        _skip_feature(backbone, "conv2_block3_1_relu", 56),
        _skip_feature(backbone, "conv1_conv", 112),
    ]

    x = backbone.output
    if tuple(x.shape[1:3]) != (7, 7):
        raise ValueError("Expected a 7x7 encoder bridge, got {}".format(x.shape[1:3]))

    for stage, (filters, skip) in enumerate(
        zip((256, 128, 64, 32), skips), start=1
    ):
        x = Conv2DTranspose(
            filters, kernel_size=(2, 2), strides=2, padding="same",
            name="decoder{}_up".format(stage)
        )(x)
        if tuple(x.shape[1:3]) != tuple(skip.shape[1:3]):
            raise ValueError(
                "Decoder stage {} size {} does not match skip size {}".format(
                    stage, x.shape[1:3], skip.shape[1:3]
                )
            )
        x = Concatenate(axis=-1, name="decoder{}_skip".format(stage))([x, skip])
        x = _decoder_block(
            x, filters, "decoder{}".format(stage),
            dropout_rate=0.1 if filters > 64 else 0.2
        )

    # Full-resolution decoder replaces simple upsampling of 112x112 logits.
    x = Conv2DTranspose(
        32, kernel_size=(2, 2), strides=2, padding="same",
        name="decoder5_up"
    )(x)
    x = _decoder_block(x, 32, "decoder5", dropout_rate=0.2)

    outputs = Conv2D(
        1, kernel_size=(1, 1), activation="sigmoid",
        name="binary_segmentation_mask"
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="ResNet50V2_Binary_UNet")
    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError("Unexpected input: {}".format(model.input_shape))
    if tuple(model.output_shape[1:]) != (224, 224, 1):
        raise ValueError("Unexpected output: {}".format(model.output_shape))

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


def build_resnet50v2_segmentation_model(
    input_shape=(224, 224, 3), num_classes=1, **kwargs
):
    """Backward-compatible interface for the original uploaded script."""
    return unet_model(input_size=input_shape, num_classes=num_classes, **kwargs)


if __name__ == "__main__":
    model = unet_model(input_size=(224, 224, 3), num_classes=1)
    model.summary()
    print("Model name:", model.name)
    print("Model input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)
