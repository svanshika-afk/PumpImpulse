"""Evaluate PumpPulse on pump test clips & run 2-epoch cross-machine adaptation on fan_phone_sim."""

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def compute_clip_scores(
    model: tf.keras.Model, X: np.ndarray, y_patch: np.ndarray, clip_ids: np.ndarray, batch_size: int = 128
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-clip mean reconstruction MSE and ground-truth labels."""
    recon = model.predict(X, batch_size=batch_size, verbose=0)
    patch_mse = np.mean((X - recon) ** 2, axis=(1, 2, 3))

    unique_clips = np.unique(clip_ids)
    clip_scores = np.zeros(len(unique_clips), dtype=np.float32)
    clip_labels = np.zeros(len(unique_clips), dtype=np.int32)

    for i, cid in enumerate(unique_clips):
        mask = clip_ids == cid
        clip_scores[i] = float(np.percentile(patch_mse[mask], 90))
        clip_labels[i] = int(y_patch[mask][0])

    return clip_scores, clip_labels


def find_optimal_threshold(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Find threshold maximizing F1 score on precision-recall curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-8)
    best_idx = int(np.argmax(f1s[:-1])) if len(thresholds) > 0 else 0
    best_thr = float(thresholds[best_idx]) if len(thresholds) > 0 else float(np.median(scores))
    best_f1 = float(f1s[best_idx])
    return best_thr, best_f1


def plot_roc_and_hist(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    auc: float,
    title_prefix: str,
    out_path: Path,
) -> None:
    """Save high-resolution ROC curve and normal-vs-abnormal MSE histogram."""
    fpr, tpr, _ = roc_curve(y_true, scores)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)

    axes[0].plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"ROC (AUC = {auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6)
    axes[0].set_title(f"{title_prefix} — ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    norm_scores = scores[y_true == 0]
    abn_scores = scores[y_true == 1]
    sns.histplot(norm_scores, bins=30, kde=True, color="#16a34a", alpha=0.55, label="Normal", ax=axes[1])
    sns.histplot(abn_scores, bins=30, kde=True, color="#dc2626", alpha=0.55, label="Abnormal", ax=axes[1])
    axes[1].axvline(threshold, color="#111827", linestyle="--", lw=2, label=f"Optimal Thr ({threshold:.4f})")
    axes[1].set_title(f"{title_prefix} — Reconstruction MSE Distribution")
    axes[1].set_xlabel("Clip Mean Reconstruction MSE")
    axes[1].set_ylabel("Clip Count")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: Path) -> None:
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5.2, 4.4), dpi=180)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Abnormal"],
        yticklabels=["Normal", "Abnormal"],
    )
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def evaluate_split(
    model: tf.keras.Model,
    npz_path: Path,
    title: str,
    roc_path: Path,
    cm_path: Path,
) -> Dict:
    """Run full CO3 evaluation on a test split."""
    data = np.load(npz_path)
    scores, y_true = compute_clip_scores(model, data["X"], data["y_patch"], data["clip_ids"])

    auc = float(roc_auc_score(y_true, scores))
    thr, best_f1 = find_optimal_threshold(y_true, scores)
    y_pred = (scores >= thr).astype(np.int32)
    acc = float(np.mean(y_pred == y_true))
    f1 = float(f1_score(y_true, y_pred))

    print(f"\n=== {title} ===")
    print(f"Clips evaluated : {len(y_true)} (Normal={np.sum(y_true == 0)}, Abnormal={np.sum(y_true == 1)})")
    print(f"ROC-AUC         : {auc:.4f}")
    print(f"Optimal Thr     : {thr:.6f}")
    print(f"F1 Score        : {f1:.4f} (Accuracy: {acc:.4f})")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Abnormal"], digits=4))

    plot_roc_and_hist(y_true, scores, thr, auc, title, roc_path)
    plot_confusion_matrix(y_true, y_pred, f"{title} Confusion Matrix", cm_path)

    return {"roc_auc": auc, "f1": f1, "accuracy": acc, "threshold": thr}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PumpPulse & run fan_phone_sim adaptation.")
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
    parser.add_argument("--adapt-epochs", type=int, default=2)
    args = parser.parse_args()

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.artifacts_dir / "pumppulse_ae.keras"
    model = tf.keras.models.load_model(model_path)

    pump_metrics = evaluate_split(
        model,
        args.data_dir / "test_pump.npz",
        "Pump Test (6dB MIMII)",
        args.artifacts_dir / "roc_and_error_pump.png",
        args.artifacts_dir / "confusion_matrix_pump.png",
    )

    print(
        "\n[CO3 Costliest Error Note] False Negative (missed fault -> pump burnout / water outage) "
        "is costlier than False Positive (extra inspection)."
    )

    # Cross-machine 2-epoch adaptation on normal fan_phone_sim clips
    X_fan_adapt = np.load(args.data_dir / "fan_phone_adapt.npy")
    print(f"\n[PumpPulse] Fine-tuning for {args.adapt_epochs} epochs on fan_phone_adapt {X_fan_adapt.shape}...")
    fan_model = tf.keras.models.clone_model(model)
    fan_model.set_weights(model.get_weights())
    fan_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4), loss="mse")
    fan_model.fit(X_fan_adapt, X_fan_adapt, epochs=args.adapt_epochs, batch_size=64, shuffle=True, verbose=1)

    fan_model_path = args.artifacts_dir / "pumppulse_fan_adapted.keras"
    fan_model.save(fan_model_path)

    fan_metrics = evaluate_split(
        fan_model,
        args.data_dir / "fan_phone_test.npz",
        "Fan Phone-Sim Test (Adapted 2 Epochs)",
        args.artifacts_dir / "roc_and_error_fan_phone.png",
        args.artifacts_dir / "confusion_matrix_fan_phone.png",
    )

    eval_config = {
        "pump": pump_metrics,
        "fan_phone_sim": fan_metrics,
        "silence_rms_min": 0.002,
    }
    with open(args.artifacts_dir / "eval_config.json", "w", encoding="utf-8") as f:
        json.dump(eval_config, f, indent=2)
    print(f"\n[PumpPulse] Saved evaluation config to {args.artifacts_dir / 'eval_config.json'}")


if __name__ == "__main__":
    main()
