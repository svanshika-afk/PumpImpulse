"""Download and extract MIMII 6dB pump and fan subsets from Zenodo (record 3384388)."""

import argparse
from pathlib import Path
import zipfile
import requests
from tqdm import tqdm


ZENODO_FILES = {
    "pump": {
        "filename": "6_dB_pump.zip",
        "url": "https://zenodo.org/records/3384388/files/6_dB_pump.zip?download=1",
        "check_dir": "pump",
    },
    "fan": {
        "filename": "6_dB_fan.zip",
        "url": "https://zenodo.org/records/3384388/files/6_dB_fan.zip?download=1",
        "check_dir": "fan",
    },
}


def has_wav_files(folder: Path) -> bool:
    """Return True if folder exists and contains at least one .wav file."""
    return folder.exists() and any(folder.rglob("*.wav"))


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    """Stream-download a file from URL to dest with a tqdm progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading {dest.name}",
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract zip_path into extract_to with a tqdm progress bar."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        with tqdm(total=len(members), desc=f"Extracting {zip_path.name}", unit="file") as pbar:
            for member in members:
                zf.extract(member, extract_to)
                pbar.update(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MIMII 6dB pump & fan datasets.")
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=["pump", "fan"],
        default=["pump", "fan"],
        help="Which subsets to download (default: pump fan).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
        help="Destination directory for raw WAV files.",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete .zip archives after successful extraction to save disk space.",
    )
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PumpPulse] Raw data directory: {args.raw_dir}")

    for name in args.targets:
        info = ZENODO_FILES[name]
        # MIMII zips unpack to either raw_dir/pump or raw_dir/6dB/pump depending on archive
        direct_dir = args.raw_dir / info["check_dir"]
        nested_dir = args.raw_dir / "6dB" / info["check_dir"]

        if has_wav_files(direct_dir) or has_wav_files(nested_dir):
            print(f"[PumpPulse] '{name}' WAV files already present. Skipping download.")
            continue

        zip_path = args.raw_dir / info["filename"]
        if not zip_path.exists():
            print(f"[PumpPulse] Fetching {info['filename']} from Zenodo...")
            download_file(info["url"], zip_path)
        else:
            print(f"[PumpPulse] Found existing archive: {zip_path}")

        print(f"[PumpPulse] Extracting {zip_path.name}...")
        extract_zip(zip_path, args.raw_dir)

        if has_wav_files(direct_dir) or has_wav_files(nested_dir):
            wav_count = sum(1 for _ in (direct_dir if has_wav_files(direct_dir) else nested_dir).rglob("*.wav"))
            print(f"[PumpPulse] Verified '{name}': {wav_count} WAV files ready.")
            if args.cleanup and zip_path.exists():
                zip_path.unlink()
                print(f"[PumpPulse] Removed {zip_path.name} to save disk space.")
        else:
            raise RuntimeError(f"Extraction finished but no WAV files found for '{name}' in {args.raw_dir}")


if __name__ == "__main__":
    main()
