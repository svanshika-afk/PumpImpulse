"""Train the PumpPulse 2D Conv Autoencoder exclusively on normal pump frames."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from model import build_autoencoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PumpPulse Autoencoder on normal pump clips.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "processed",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[PumpPulse] TensorFlow {tf.__version__} | GPUs detected: {len(gpus)}")

    X_train = np.load(args.data_dir / "train_normal.npy")
    X_val = np.load(args.data_dir / "val_normal.npy")
    print(f"[PumpPulse] Loaded train_normal={X_train.shape}, val_normal={X_val.shape}")

    model = build_autoencoder(input_shape=X_train.shape[1:])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="mse",
    )
    model.summary()

    best_model_path = args.artifacts_dir / "pumppulse_ae.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    # Plot training & validation loss curve
    plt.figure(figsize=(8, 4.5), dpi=150)
    plt.plot(history.history["loss"], label="Train MSE Loss", linewidth=2)
    plt.plot(history.history["val_loss"], label="Validation MSE Loss", linewidth=2)
    plt.title("PumpPulse Autoencoder Training Curve (Normal Pump Only)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    loss_plot = args.artifacts_dir / "training_loss.png"
    plt.savefig(loss_plot)
    plt.close()

    print(f"[PumpPulse] Best model saved to {best_model_path}")
    print(f"[PumpPulse] Loss curve saved to {loss_plot}")


if __name__ == "__main__":
    main()
