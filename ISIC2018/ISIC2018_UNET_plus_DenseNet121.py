"""DenseNet121 encoder + U-Net-style decoder for binary ISIC2018 segmentation.

Compatible with ISIC2018_combined_aug_load.py, which supplies:
  images: float32 RGB in [0, 1], shape (batch, 224, 224, 3)
  masks:  float32 0/1, shape (batch, 224, 224, 1)

Requires TensorFlow/Keras and (for weights='imagenet') pretrained DenseNet121 weights.
"""

import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    UpSampling2D,
    Concatenate,
    Normalization,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adamax

# Reuse the EXACT metric definitions from the original binary U-Net.
from ISIC2018_UNET_model import binary_iou, dice_coefficient


def decoder_block(x, skip, filters, block_name):
    """U-Net decoder: upsample -> 2x2 conv -> skip -> two 3x3 convs."""
    x = UpSampling2D(size=(2, 2), interpolation="nearest",
                     name=f"{block_name}_upsample")(x)
    x = Conv2D(filters, 2, activation="relu", padding="same",
               kernel_initializer="he_normal",
               name=f"{block_name}_upconv")(x)
    if skip is not None:
        x = Concatenate(axis=-1, name=f"{block_name}_skip")([x, skip])
    x = Conv2D(filters, 3, activation="relu", padding="same",
               kernel_initializer="he_normal",
               name=f"{block_name}_conv1")(x)
    x = Conv2D(filters, 3, activation="relu", padding="same",
               kernel_initializer="he_normal",
               name=f"{block_name}_conv2")(x)
    return x


def unet_dense(IMG_HEIGHT=224, IMG_WIDTH=224, IMG_CHANNELS=3,
               num_classes=1, freeze_encoder=True, weights="imagenet"):
    """Construct binary DenseNet121-U-Net for 224x224 RGB images.

    freeze_encoder=True freezes the ImageNet-pretrained encoder while the
    decoder trains.  After a first training stage, the encoder can be
    fine-tuned separately with a smaller learning rate.
    """
    if (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS) != (224, 224, 3):
        raise ValueError("This model is configured for input shape (224, 224, 3).")
    if num_classes != 1:
        raise ValueError("Binary lesion segmentation requires num_classes=1.")

    inputs = Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), name="rgb_input")

    # Your loader ALREADY scales RGB pixels to [0, 1].
    # DenseNet121 ImageNet weights expect 'torch' normalization:
    # (RGB / 255 - mean) / std.  Here RGB / 255 is already done.
    # Using a built-in Normalization layer avoids non-serializable Lambda code.
    x = Normalization(
        axis=-1,
        mean=[0.485, 0.456, 0.406],
        variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
        name="imagenet_preprocessing",
    )(inputs)

    backbone = DenseNet121(
        include_top=False,
        weights=weights,
        input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS),
    )
    # Feature maps at 112x112, 56x56, 28x28, 14x14, and 7x7.
    feature_extractor = Model(
        inputs=backbone.input,
        outputs=[
            backbone.get_layer("conv1/relu").output,     # 112x112
            backbone.get_layer("pool2_relu").output,    # 56x56
            backbone.get_layer("pool3_relu").output,    # 28x28
            backbone.get_layer("pool4_relu").output,    # 14x14
            backbone.output,                             # 7x7
        ],
        name="densenet121_encoder",
    )
    feature_extractor.trainable = not freeze_encoder

    # Keep DenseNet's BatchNorm in inference mode even if fine-tuning later;
    # trainable convolution weights still receive gradients if enabled.
    skip112, skip56, skip28, skip14, bridge = feature_extractor(
        x, training=False
    )

    # U-Net-style decoder: reach the full 224x224 resolution directly.
    # The original DenseNet U-Net only decoded to 112x112 before resizing.
    x = decoder_block(bridge,  skip14, 256, "decoder14")
    x = decoder_block(x,       skip28, 128, "decoder28")
    x = decoder_block(x,       skip56,  64, "decoder56")
    x = decoder_block(x,      skip112,  32, "decoder112")
    x = decoder_block(x,         None,  16, "decoder224")

    outputs = Conv2D(1, (1, 1), activation="sigmoid",
                     name="binary_mask")(x)

    model = Model(inputs=inputs, outputs=outputs, name="DenseNet121_Binary_UNet")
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


def unet_model(input_size=(224, 224, 3), num_classes=1):
    """Optional API alias matching the original ISIC2018_UNET_model.py."""
    return unet_dense(*input_size, num_classes=num_classes)


if __name__ == "__main__":
    model = unet_dense(224, 224, 3, num_classes=1)
    model.summary()
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 224, 224, 1)
