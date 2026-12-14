"""Lightweight, TFLite-Micro-friendly 2D Convolutional Autoencoder for (64, 32, 1) Log-Mel patches."""

from typing import Tuple
import tensorflow as tf
from tensorflow.keras import layers, models


def build_autoencoder(input_shape: Tuple[int, int, int] = (64, 32, 1)) -> tf.keras.Model:
    """Build a compact 2D Conv Autoencoder using only TFLite-Micro-compatible ops.

    Uses layers.Resizing(..., interpolation='nearest') with explicit static dimensions
    so TFLite lowers cleanly to RESIZE_NEAREST_NEIGHBOR without dynamic shape ops or
    Conv2DTranspose.
    """
    inputs = layers.Input(shape=input_shape, name="mel_input")

    # Encoder
    x = layers.Conv2D(8, (3, 3), padding="same", activation="relu", name="enc_conv1")(inputs)
    x = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool1")(x)  # (32, 16, 8)
    x = layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="enc_conv2")(x)
    x = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool2")(x)  # (16, 8, 16)
    x = layers.Conv2D(4, (3, 3), padding="same", activation="relu", name="enc_conv3")(x)
    encoded = layers.MaxPooling2D((2, 2), padding="same", name="bottleneck")(x)  # (8, 4, 4)

    # Decoder (static Resizing -> RESIZE_NEAREST_NEIGHBOR in TFLite Micro)
    x = layers.Resizing(16, 8, interpolation="nearest", name="dec_up1")(encoded)
    x = layers.Conv2D(16, (3, 3), padding="same", activation="relu", name="dec_conv1")(x)
    x = layers.Resizing(32, 16, interpolation="nearest", name="dec_up2")(x)
    x = layers.Conv2D(8, (3, 3), padding="same", activation="relu", name="dec_conv2")(x)
    x = layers.Resizing(64, 32, interpolation="nearest", name="dec_up3")(x)
    outputs = layers.Conv2D(1, (3, 3), padding="same", activation="linear", name="reconstructed")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="PumpPulseAutoencoder")


if __name__ == "__main__":
    model = build_autoencoder()
    model.summary()
