"""Interactive PumpPulse dashboard for test clips & live/freshly recorded audio."""

import json
import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from preprocess import SR, slice_patches, wav_to_log_mel  # noqa: E402

DATA_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"


@st.cache_resource
def load_tflite_interpreter():
    int8_path = ARTIFACTS_DIR / "pumppulse_int8.tflite"
    fp32_path = ARTIFACTS_DIR / "pumppulse_fp32.tflite"
    model_path = int8_path if int8_path.exists() else fp32_path
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter, model_path.name


def load_configs():
    norm = np.load(DATA_DIR / "norm_stats.npz")
    mean, std = float(norm["mean"]), float(norm["std"])
    cfg_path = ARTIFACTS_DIR / "eval_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        threshold = float(cfg["pump"]["threshold"])
        silence_rms = float(cfg.get("silence_rms_min", 0.002))
    else:
        threshold = 0.5
        silence_rms = 0.002
    manifest = json.loads((DATA_DIR / "test_manifest.json").read_text(encoding="utf-8"))
    return mean, std, threshold, silence_rms, manifest


def run_tflite_inference(interpreter, patches: np.ndarray):
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_dtype = in_det["dtype"]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    recons = []
    for i in range(len(patches)):
        x = patches[i : i + 1]
        if in_dtype == np.int8:
            q_in = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
            interpreter.set_tensor(in_det["index"], q_in)
        else:
            interpreter.set_tensor(in_det["index"], x.astype(np.float32))
        interpreter.invoke()
        out = interpreter.get_tensor(out_det["index"])
        if out_det["dtype"] == np.int8:
            out = (out.astype(np.float32) - out_zp) * out_scale
        recons.append(out[0])
    return np.stack(recons, axis=0)


def plot_three_panels(orig: np.ndarray, recon: np.ndarray):
    residual = np.abs(orig - recon)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=140)
    titles = ["Input Log-Mel", "Reconstructed Log-Mel", "Residual |Input - Recon|"]
    mats = [orig[:, :, 0], recon[:, :, 0], residual[:, :, 0]]
    cmaps = ["viridis", "viridis", "hot"]

    for ax, title, mat, cmap in zip(axes, titles, mats, cmaps):
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("Time Frames (32)")
        ax.set_ylabel("Mel Bins (64)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="PumpPulse TinyML Demo", layout="wide")
    st.title("PumpPulse: Edge Acoustic Anomaly Detection")
    st.caption(
        "Unsupervised 2D Conv Autoencoder (TFLite INT8) for Industrial Water Pump & Fan Monitoring | "
        "Dataset: MIMII 6dB (Zenodo)"
    )

    interpreter, model_name = load_tflite_interpreter()
    mean, std, threshold, silence_rms, manifest = load_configs()
    st.sidebar.success(f"Loaded edge model: `{model_name}`")
    st.sidebar.metric("Optimal MSE Threshold", f"{threshold:.4f}")

    mode = st.sidebar.radio(
        "Input Source",
        ["Test Dataset Clips", "Live Microphone / Upload WAV"],
    )

    y = None
    sample_desc = ""

    if mode == "Test Dataset Clips":
        category = st.sidebar.selectbox(
            "Clip Category",
            ["Normal Pump", "Abnormal Pump", "Simulated Phone Fan Fault"],
        )
        if category == "Normal Pump":
            pool = [e for e in manifest["pump_test"] if e["label"] == 0]
        elif category == "Abnormal Pump":
            pool = [e for e in manifest["pump_test"] if e["label"] == 1]
        else:
            pool = [e for e in manifest["fan_phone_test"] if e["label"] == 1]

        idx = st.sidebar.slider("Select Clip Index", 0, max(0, len(pool) - 1), 0)
        entry = pool[idx]
        wav_path = Path(entry["wav_path"])
        if wav_path.exists():
            y, _ = librosa.load(wav_path, sr=SR, mono=True)
            st.audio(str(wav_path))
            sample_desc = f"{category} — `{wav_path.name}`"
        else:
            st.error(f"Audio file not found: {wav_path}")
    else:
        st.subheader("Live / Freshly Recorded Sensor Input")
        mic_audio = st.audio_input("Record machine sound (microphone)")
        uploaded = st.file_uploader("Or upload a freshly recorded .wav clip", type=["wav"])
        source = mic_audio if mic_audio is not None else uploaded
        if source is not None:
            st.audio(source)
            y_raw, file_sr = sf.read(source)
            if y_raw.ndim > 1:
                y_raw = np.mean(y_raw, axis=1)
            if file_sr != SR:
                y = librosa.resample(y_raw.astype(np.float32), orig_sr=file_sr, target_sr=SR)
            else:
                y = y_raw.astype(np.float32)
            sample_desc = "Live / Freshly Recorded Audio"

    if y is not None:
        rms = float(np.sqrt(np.mean(y**2)))
        st.markdown(f"**Source:** {sample_desc} | **RMS Energy:** `{rms:.5f}`")

        if rms < silence_rms:
            st.warning(
                f"SILENCE / LOW SIGNAL DETECTED (RMS {rms:.5f} < {silence_rms:.5f}). "
                "Skipping anomaly alarm to avoid false positives on background silence."
            )
            return

        log_mel = wav_to_log_mel(y, sr=SR)
        patches = (slice_patches(log_mel) - mean) / std
        recons = run_tflite_inference(interpreter, patches)
        patch_mses = np.mean((patches - recons) ** 2, axis=(1, 2, 3))
        clip_mse = float(np.percentile(patch_mses, 90))
        worst_idx = int(np.argmax(patch_mses))

        col1, col2, col3 = st.columns(3)
        col1.metric("Clip Mean MSE", f"{clip_mse:.4f}")
        col2.metric("Threshold", f"{threshold:.4f}")
        if clip_mse >= threshold:
            col3.error("ANOMALY DETECTED")
        else:
            col3.success("NORMAL")

        fig = plot_three_panels(patches[worst_idx], recons[worst_idx])
        st.pyplot(fig)


if __name__ == "__main__":
    main()
