"""Export PumpPulse to FP32 & Full-INT8 TFLite, benchmark size/AUC/latency, and emit ESP32 C headers."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score


def convert_to_tflite(
    model: tf.keras.Model,
    out_fp32: Path,
    out_int8: Path,
    calib_data: np.ndarray,
) -> None:
    """Convert Keras model to both FP32 and Full-INT8 .tflite."""
    # 1. Float32 TFLite
    converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_fp32 = converter_fp32.convert()
    out_fp32.write_bytes(tflite_fp32)

    # 2. Full INT8 TFLite with representative dataset
    def representative_dataset():
        n_calib = min(200, len(calib_data))
        for i in range(n_calib):
            yield [calib_data[i : i + 1].astype(np.float32)]

    converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_int8.representative_dataset = representative_dataset
    converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_int8.inference_input_type = tf.int8
    converter_int8.inference_output_type = tf.int8
    tflite_int8 = converter_int8.convert()
    out_int8.write_bytes(tflite_int8)


def benchmark_tflite(
    tflite_path: Path,
    X_test: np.ndarray,
    y_patch: np.ndarray,
    clip_ids: np.ndarray,
    threshold: float,
    latency_runs: int = 100,
) -> Dict:
    """Evaluate a .tflite model on clip ROC-AUC, F1, accuracy, size (KB), and CPU latency."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    in_dtype = input_details["dtype"]
    in_scale, in_zp = input_details["quantization"]
    out_scale, out_zp = output_details["quantization"]

    patch_mse = np.zeros(len(X_test), dtype=np.float32)
    for i in range(len(X_test)):
        sample = X_test[i : i + 1]
        if in_dtype == np.int8:
            q_in = np.clip(np.round(sample / in_scale + in_zp), -128, 127).astype(np.int8)
            interpreter.set_tensor(input_details["index"], q_in)
        else:
            interpreter.set_tensor(input_details["index"], sample.astype(np.float32))

        interpreter.invoke()
        out = interpreter.get_tensor(output_details["index"])
        if output_details["dtype"] == np.int8:
            out = (out.astype(np.float32) - out_zp) * out_scale
        patch_mse[i] = float(np.mean((sample - out) ** 2))

    # Per-clip aggregation (90th percentile catches transient faults)
    unique_clips = np.unique(clip_ids)
    clip_scores = np.array([np.percentile(patch_mse[clip_ids == c], 90) for c in unique_clips], dtype=np.float32)
    clip_labels = np.array([y_patch[clip_ids == c][0] for c in unique_clips], dtype=np.int32)

    auc = float(roc_auc_score(clip_labels, clip_scores))
    y_pred = (clip_scores >= threshold).astype(np.int32)
    acc = float(np.mean(y_pred == clip_labels))
    f1 = float(f1_score(clip_labels, y_pred))

    # Latency benchmark (ms per patch)
    sample0 = X_test[0:1]
    if in_dtype == np.int8:
        sample0 = np.clip(np.round(sample0 / in_scale + in_zp), -128, 127).astype(np.int8)
    else:
        sample0 = sample0.astype(np.float32)

    for _ in range(10):
        interpreter.set_tensor(input_details["index"], sample0)
        interpreter.invoke()

    t0 = time.perf_counter()
    for _ in range(latency_runs):
        interpreter.set_tensor(input_details["index"], sample0)
        interpreter.invoke()
    elapsed_ms = ((time.perf_counter() - t0) / latency_runs) * 1000.0

    size_kb = tflite_path.stat().st_size / 1024.0
    return {
        "file": tflite_path.name,
        "size_kb": round(size_kb, 2),
        "roc_auc": round(auc, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "latency_ms_per_patch": round(elapsed_ms, 3),
        "input_scale": float(in_scale),
        "input_zp": int(in_zp),
        "output_scale": float(out_scale),
        "output_zp": int(out_zp),
        "patch_mse": patch_mse,
    }


def write_c_headers(
    tflite_int8_path: Path,
    out_dir: Path,
    X_test: np.ndarray,
    y_patch: np.ndarray,
    patch_mse: np.ndarray,
    threshold: float,
    quant_info: Tuple[float, int],
) -> None:
    """Emit model_data.h and sample_frames.h for Wokwi ESP32 TFLite Micro deployment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = tflite_int8_path.read_bytes()
    hex_lines = []
    for i in range(0, len(raw), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in raw[i : i + 12])
        hex_lines.append(f"  {chunk}")

    model_h = (
        "#ifndef PUMPPULSE_MODEL_DATA_H\n"
        "#define PUMPPULSE_MODEL_DATA_H\n\n"
        f"#define PUMPPULSE_MSE_THRESHOLD {threshold:.6f}f\n\n"
        f"const unsigned int pumppulse_int8_tflite_len = {len(raw)};\n"
        "alignas(8) const unsigned char pumppulse_int8_tflite[] = {\n"
        + ",\n".join(hex_lines)
        + "\n};\n\n#endif\n"
    )
    (out_dir / "model_data.h").write_text(model_h, encoding="utf-8")

    # Emit lowest-MSE normal frame and highest-MSE abnormal frame (64x32 = 2048 bytes)
    in_scale, in_zp = quant_info
    norm_indices = np.where(y_patch == 0)[0]
    abn_indices = np.where(y_patch == 1)[0]
    norm_idx = int(norm_indices[np.argmin(patch_mse[norm_indices])])
    abn_idx = int(abn_indices[np.argmax(patch_mse[abn_indices])])

    def to_int8_array(name: str, patch: np.ndarray) -> str:
        q = np.clip(np.round(patch.flatten() / in_scale + in_zp), -128, 127).astype(np.int8)
        rows = [
            "  " + ", ".join(str(int(v)) for v in q[i : i + 16])
            for i in range(0, len(q), 16)
        ]
        return f"const int8_t {name}[2048] = {{\n" + ",\n".join(rows) + "\n};"

    samples_h = (
        "#ifndef PUMPPULSE_SAMPLE_FRAMES_H\n"
        "#define PUMPPULSE_SAMPLE_FRAMES_H\n\n"
        "#include <stdint.h>\n\n"
        + to_int8_array("sample_normal_frame", X_test[norm_idx])
        + "\n\n"
        + to_int8_array("sample_abnormal_frame", X_test[abn_idx])
        + "\n\n#endif\n"
    )
    (out_dir / "sample_frames.h").write_text(samples_h, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PumpPulse to FP32/INT8 TFLite and ESP32 C headers.")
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
    parser.add_argument(
        "--esp32-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "esp32_wokwi",
    )
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.artifacts_dir / "pumppulse_ae.keras")
    X_train = np.load(args.data_dir / "train_normal.npy")
    test_data = np.load(args.data_dir / "test_pump.npz")

    threshold = 0.5
    eval_cfg_path = args.artifacts_dir / "eval_config.json"
    if eval_cfg_path.exists():
        cfg = json.loads(eval_cfg_path.read_text(encoding="utf-8"))
        threshold = float(cfg["pump"]["threshold"])

    fp32_path = args.artifacts_dir / "pumppulse_fp32.tflite"
    int8_path = args.artifacts_dir / "pumppulse_int8.tflite"

    print("[PumpPulse] Converting Keras model to FP32 and Full-INT8 TFLite...")
    convert_to_tflite(model, fp32_path, int8_path, X_train)

    fp32_stats = benchmark_tflite(
        fp32_path, test_data["X"], test_data["y_patch"], test_data["clip_ids"], threshold
    )
    int8_stats = benchmark_tflite(
        int8_path, test_data["X"], test_data["y_patch"], test_data["clip_ids"], threshold
    )

    print("\n=== TFLite Optimization Benchmark (CO2) ===")
    header = f"{'Version':<24} | {'Size (KB)':>9} | {'ROC-AUC':>7} | {'F1':>6} | {'Acc':>6} | {'Latency (ms)':>12}"
    print(header)
    print("-" * len(header))
    for s in (fp32_stats, int8_stats):
        print(
            f"{s['file']:<24} | {s['size_kb']:>9.2f} | {s['roc_auc']:>7.4f} | "
            f"{s['f1']:>6.4f} | {s['accuracy']:>6.4f} | {s['latency_ms_per_patch']:>12.3f}"
        )

    int8_patch_mse = int8_stats.pop("patch_mse")
    fp32_stats.pop("patch_mse", None)

    write_c_headers(
        int8_path,
        args.esp32_dir,
        test_data["X"],
        test_data["y_patch"],
        int8_patch_mse,
        threshold,
        (int8_stats["input_scale"], int8_stats["input_zp"]),
    )
    with open(args.artifacts_dir / "tflite_benchmark.json", "w", encoding="utf-8") as f:
        json.dump({"fp32": fp32_stats, "int8": int8_stats}, f, indent=2)

    print(f"\n[PumpPulse] Exported ESP32 C headers to {args.esp32_dir}")


if __name__ == "__main__":
    main()
