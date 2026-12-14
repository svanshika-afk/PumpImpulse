"""Preprocess MIMII 6dB pump & fan audio into leak-free Log-Mel patches and phone-sim splits."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt
from tqdm import tqdm

SR = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
FRAMES_PER_PATCH = 32
PATCH_STRIDE = 16  # 50% overlap


def find_machine_wavs(raw_dir: Path, machine: str) -> Dict[str, List[Path]]:
    """Collect normal and abnormal WAV paths for a machine type (pump or fan)."""
    candidates = [raw_dir / machine, raw_dir / "6dB" / machine]
    base = next((c for c in candidates if c.exists()), None)
    if base is None:
        raise FileNotFoundError(f"Could not find '{machine}' folder under {raw_dir}")

    normal_files = sorted(base.glob("id_*/normal/*.wav"))
    abnormal_files = sorted(base.glob("id_*/abnormal/*.wav"))
    if not normal_files or not abnormal_files:
        raise RuntimeError(f"Missing normal/abnormal WAVs in {base}")
    return {"normal": normal_files, "abnormal": abnormal_files}


def apply_phone_filter(y: np.ndarray, sr: int = SR, noise_std: float = 0.005, seed: int = 42) -> np.ndarray:
    """Apply a 300-3400 Hz telephony bandpass filter + light Gaussian room noise."""
    sos = butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
    filtered = sosfilt(sos, y).astype(np.float32)
    rng = np.random.default_rng(seed)
    noisy = filtered + rng.normal(0.0, noise_std, size=filtered.shape).astype(np.float32)
    max_val = np.max(np.abs(noisy)) + 1e-8
    if max_val > 1.0:
        noisy = noisy / max_val
    return noisy


def wav_to_log_mel(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Compute (n_mels, time_steps) Log-Mel spectrogram in dB."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, power=2.0
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def slice_patches(log_mel: np.ndarray, width: int = FRAMES_PER_PATCH, stride: int = PATCH_STRIDE) -> np.ndarray:
    """Slice (64, T) spectrogram into (N, 64, 32, 1) NHWC patches."""
    t_steps = log_mel.shape[1]
    patches = []
    for start in range(0, t_steps - width + 1, stride):
        patches.append(log_mel[:, start : start + width])
    if not patches:
        pad = np.pad(log_mel, ((0, 0), (0, max(0, width - t_steps))), mode="edge")[:, :width]
        patches.append(pad)
    arr = np.stack(patches, axis=0)[..., np.newaxis]
    return arr.astype(np.float32)


def extract_clips(
    files: List[Path],
    label: int,
    phone_sim: bool = False,
    desc: str = "Processing",
    save_sim_dir: Path | None = None,
    max_sim_save: int = 5,
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """Extract patches and clip-level metadata from a list of WAV files."""
    all_patches: List[np.ndarray] = []
    clip_ids: List[int] = []
    manifest_entries: List[Dict] = []

    for clip_idx, wav_path in enumerate(tqdm(files, desc=desc, unit="clip")):
        y, _ = librosa.load(wav_path, sr=SR, mono=True)
        audio_ref = str(wav_path)

        if phone_sim:
            y = apply_phone_filter(y, sr=SR, seed=42 + clip_idx)
            if save_sim_dir is not None and clip_idx < max_sim_save:
                save_sim_dir.mkdir(parents=True, exist_ok=True)
                sim_wav = save_sim_dir / f"fan_phone_{'abn' if label == 1 else 'norm'}_{clip_idx}.wav"
                sf.write(sim_wav, y, SR)
                audio_ref = str(sim_wav)

        log_mel = wav_to_log_mel(y, sr=SR)
        patches = slice_patches(log_mel)
        all_patches.append(patches)
        clip_ids.extend([clip_idx] * len(patches))
        manifest_entries.append(
            {
                "clip_idx": clip_idx,
                "label": int(label),
                "wav_path": audio_ref,
                "num_patches": int(len(patches)),
            }
        )

    X = np.concatenate(all_patches, axis=0)
    return X, np.array(clip_ids, dtype=np.int32), manifest_entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess MIMII pump & fan WAVs into Log-Mel patches.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "processed",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Pump: clip-level split BEFORE windowing (zero data leakage)
    pump_wavs = find_machine_wavs(args.raw_dir, "pump")
    pump_norm = list(pump_wavs["normal"])
    rng.shuffle(pump_norm)

    n_total = len(pump_norm)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    train_files = pump_norm[:n_train]
    val_files = pump_norm[n_train : n_train + n_val]
    test_norm_files = pump_norm[n_train + n_val :]
    test_abn_files = list(pump_wavs["abnormal"])

    print(
        f"[PumpPulse] Pump clip split -> train_normal={len(train_files)}, "
        f"val_normal={len(val_files)}, test_normal={len(test_norm_files)}, "
        f"test_abnormal={len(test_abn_files)}"
    )

    X_train, _, _ = extract_clips(train_files, label=0, desc="Pump train (normal)")
    X_val, _, _ = extract_clips(val_files, label=0, desc="Pump val (normal)")
    X_test_n, ids_n, man_n = extract_clips(test_norm_files, label=0, desc="Pump test (normal)")
    X_test_a, ids_a, man_a = extract_clips(test_abn_files, label=1, desc="Pump test (abnormal)")

    # Offset abnormal clip_ids so all test clips have unique IDs
    offset = len(man_n)
    ids_a = ids_a + offset
    for entry in man_a:
        entry["clip_idx"] += offset

    X_test = np.concatenate([X_test_n, X_test_a], axis=0)
    y_test_patch = np.concatenate(
        [np.zeros(len(X_test_n), dtype=np.int32), np.ones(len(X_test_a), dtype=np.int32)]
    )
    test_clip_ids = np.concatenate([ids_n, ids_a], axis=0)

    # Compute standardization stats ONLY on normal training data
    mean = float(np.mean(X_train))
    std = float(np.std(X_train) + 1e-6)
    X_train = ((X_train - mean) / std).astype(np.float32)
    X_val = ((X_val - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    np.save(args.out_dir / "train_normal.npy", X_train)
    np.save(args.out_dir / "val_normal.npy", X_val)
    np.savez(
        args.out_dir / "test_pump.npz",
        X=X_test,
        y_patch=y_test_patch,
        clip_ids=test_clip_ids,
    )
    np.savez(args.out_dir / "norm_stats.npz", mean=np.float32(mean), std=np.float32(std))

    # 2. Fan Phone Simulation: 300-3400 Hz bandpass + light Gaussian room noise
    fan_wavs = find_machine_wavs(args.raw_dir, "fan")
    fan_norm = list(fan_wavs["normal"])
    rng.shuffle(fan_norm)
    n_fan_adapt = max(1, int(0.30 * len(fan_norm)))
    fan_adapt_files = fan_norm[:n_fan_adapt]
    fan_test_norm_files = fan_norm[n_fan_adapt:]
    fan_test_abn_files = list(fan_wavs["abnormal"])

    sim_audio_dir = args.out_dir / "sim_audio"
    X_fan_adapt, _, _ = extract_clips(
        fan_adapt_files, label=0, phone_sim=True, desc="Fan phone-sim adapt (normal)"
    )
    X_fan_n, f_ids_n, f_man_n = extract_clips(
        fan_test_norm_files,
        label=0,
        phone_sim=True,
        desc="Fan phone-sim test (normal)",
        save_sim_dir=sim_audio_dir,
    )
    X_fan_a, f_ids_a, f_man_a = extract_clips(
        fan_test_abn_files,
        label=1,
        phone_sim=True,
        desc="Fan phone-sim test (abnormal)",
        save_sim_dir=sim_audio_dir,
    )

    f_offset = len(f_man_n)
    f_ids_a = f_ids_a + f_offset
    for entry in f_man_a:
        entry["clip_idx"] += f_offset

    X_fan_test = np.concatenate([X_fan_n, X_fan_a], axis=0)
    y_fan_patch = np.concatenate(
        [np.zeros(len(X_fan_n), dtype=np.int32), np.ones(len(X_fan_a), dtype=np.int32)]
    )
    fan_clip_ids = np.concatenate([f_ids_n, f_ids_a], axis=0)

    X_fan_adapt = ((X_fan_adapt - mean) / std).astype(np.float32)
    X_fan_test = ((X_fan_test - mean) / std).astype(np.float32)

    np.save(args.out_dir / "fan_phone_adapt.npy", X_fan_adapt)
    np.savez(
        args.out_dir / "fan_phone_test.npz",
        X=X_fan_test,
        y_patch=y_fan_patch,
        clip_ids=fan_clip_ids,
    )

    manifest = {
        "pump_test": man_n + man_a,
        "fan_phone_test": f_man_n + f_man_a,
    }
    with open(args.out_dir / "test_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[PumpPulse] Saved processed arrays to {args.out_dir}\n"
        f"  train_normal: {X_train.shape}, val_normal: {X_val.shape}, test_pump: {X_test.shape}\n"
        f"  fan_phone_adapt: {X_fan_adapt.shape}, fan_phone_test: {X_fan_test.shape}\n"
        f"  norm_stats: mean={mean:.4f}, std={std:.4f}"
    )


if __name__ == "__main__":
    main()
