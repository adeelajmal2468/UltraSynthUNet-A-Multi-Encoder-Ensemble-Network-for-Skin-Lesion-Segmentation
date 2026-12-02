"""ISIC2018 binary U-Net: same architecture and metrics as HAM10000."""
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    UpSampling2D,
    Concatenate,
    Dropout
)
from tensorflow.keras.optimizers import Adamax


# --------------------------------------------------
# BINARY IoU METRIC
# --------------------------------------------------

def binary_iou(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)

    y_pred = tf.cast(
        y_pred >= 0.5,
        tf.float32
    )

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=[1, 2, 3]
    )

    union = tf.reduce_sum(
        y_true + y_pred - y_true * y_pred,
        axis=[1, 2, 3]
    )

    iou = (
        intersection + 1e-7
    ) / (
        union + 1e-7
    )

    return tf.reduce_mean(iou)


# --------------------------------------------------
# DICE COEFFICIENT
# --------------------------------------------------

def dice_coefficient(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)

    y_pred = tf.cast(
        y_pred >= 0.5,
        tf.float32
    )

    intersection = tf.reduce_sum(
        y_true * y_pred,
        axis=[1, 2, 3]
    )

    total = (
        tf.reduce_sum(y_true, axis=[1, 2, 3])
        +
        tf.reduce_sum(y_pred, axis=[1, 2, 3])
    )

    dice = (
        2.0 * intersection + 1e-7
    ) / (
        total + 1e-7
    )

    return tf.reduce_mean(dice)


# --------------------------------------------------
# BINARY U-NET MODEL
# --------------------------------------------------

def unet_model(input_size=(224, 224, 3), num_classes=1):

    if num_classes != 1:
        raise ValueError(
            "Binary segmentation requires num_classes=1"
        )

    inputs = Input(shape=input_size)

    # --------------------------------------------------
    # ENCODER BLOCK 1
    # --------------------------------------------------

    conv1 = Conv2D(
        64, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(inputs)

    conv1 = Conv2D(
        64, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(conv1)

    pool1 = MaxPooling2D(
        pool_size=(2, 2)
    )(conv1)

    # --------------------------------------------------
    # ENCODER BLOCK 2
    # --------------------------------------------------

    conv2 = Conv2D(
        128, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(pool1)

    conv2 = Conv2D(
        128, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(conv2)

    pool2 = MaxPooling2D(
        pool_size=(2, 2)
    )(conv2)

    # --------------------------------------------------
    # ENCODER BLOCK 3
    # --------------------------------------------------

    conv3 = Conv2D(
        256, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(pool2)

    conv3 = Conv2D(
        256, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(conv3)

    pool3 = MaxPooling2D(
        pool_size=(2, 2)
    )(conv3)

    # --------------------------------------------------
    # BOTTLENECK
    # --------------------------------------------------

    conv4 = Conv2D(
        512, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(pool3)

    conv4 = Conv2D(
        512, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(conv4)

    drop4 = Dropout(0.5)(conv4)

    # --------------------------------------------------
    # DECODER BLOCK 1
    # --------------------------------------------------

    up5 = UpSampling2D(
        size=(2, 2)
    )(drop4)

    up5 = Conv2D(
        256, 2,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(up5)

    merge5 = Concatenate(axis=3)(
        [conv3, up5]
    )

    conv5 = Conv2D(
        256, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(merge5)

    conv5 = Conv2D(
        256, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(conv5)

    # --------------------------------------------------
    # DECODER BLOCK 2
    # --------------------------------------------------

    up6 = UpSampling2D(
        size=(2, 2)
    )(conv5)

    up6 = Conv2D(
        128, 2,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(up6)

    merge6 = Concatenate(axis=3)(
        [conv2, up6]
    )

    conv6 = Conv2D(
        128, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(merge6)

    conv6 = Conv2D(
        128, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(conv6)

    # --------------------------------------------------
    # DECODER BLOCK 3
    # --------------------------------------------------

    up7 = UpSampling2D(
        size=(2, 2)
    )(conv6)

    up7 = Conv2D(
        64, 2,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(up7)

    merge7 = Concatenate(axis=3)(
        [conv1, up7]
    )

    conv7 = Conv2D(
        64, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(merge7)

    conv7 = Conv2D(
        64, 3,
        activation='relu',
        padding='same',
        kernel_initializer='he_normal'
    )(conv7)

    # --------------------------------------------------
    # OUTPUT LAYER FOR BINARY SEGMENTATION
    # --------------------------------------------------

    outputs = Conv2D(
        1,
        kernel_size=(1, 1),
        activation='sigmoid'
    )(conv7)

    # --------------------------------------------------
    # BUILD MODEL
    # --------------------------------------------------

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="ISIC2018_Binary_UNet"
    )

    # --------------------------------------------------
    # COMPILE MODEL
    # --------------------------------------------------

    model.compile(
        optimizer=Adamax(
            learning_rate=0.001
        ),

        loss='binary_crossentropy',

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name='binary_accuracy'
            ),
            binary_iou,
            dice_coefficient,
            tf.keras.metrics.Precision(
                name='precision'
            ),
            tf.keras.metrics.Recall(
                name='recall'
            )
        ]
    )

    model.summary()

    return model


# --------------------------------------------------
# INITIALIZE MODEL
# --------------------------------------------------

if __name__ == "__main__":

    model = unet_model(
        input_size=(224, 224, 3),
        num_classes=1
    )

    print("\nModel input shape:", model.input_shape)
    print("Model output shape:", model.output_shape)
