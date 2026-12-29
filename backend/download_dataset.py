"""
Downloads a balanced real/fake speech dataset from Hugging Face:
  garystafford/deepfake-audio-detection (16 kHz mono: real human speech
  vs ElevenLabs, Kokoro, Hume AI, Amazon Polly, Luvvoice, Speechify).

Saves WAV files directly into backend/dataset/real and backend/dataset/fake.
No Kaggle login or manual zip extraction required.
"""
import argparse
import io
import os
import soundfile as sf
from datasets import Audio, load_dataset

from config import Config

DATASET_ID = "garystafford/deepfake-audio-detection"


def label_to_class(raw_label, label_names):
    if label_names and 0 <= raw_label < len(label_names):
        name = label_names[raw_label].lower()
        if "real" in name or "human" in name or "bonafide" in name:
            return "real"
        if "fake" in name or "synth" in name or "spoof" in name or "ai" in name:
            return "fake"
    return "real" if int(raw_label) == 0 else "fake"


def main():
    parser = argparse.ArgumentParser(description="Download real/fake speech dataset.")
    parser.add_argument(
        "--per-class",
        type=int,
        default=300,
        help="How many samples to save per class (default: 300; max ~933).",
    )
    args = parser.parse_args()

    real_dir = os.path.join(Config.DATASET_DIR, "real")
    fake_dir = os.path.join(Config.DATASET_DIR, "fake")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    print(f"Downloading '{DATASET_ID}' from Hugging Face (~1.16 GB, cached locally)...")
    ds = load_dataset(DATASET_ID, split="train")

    label_feature = ds.features.get("label")
    label_names = getattr(label_feature, "names", None)
    print(f"Detected label mapping: {label_names}")

    # Disable torch/ffmpeg auto-decode; decode bytes directly with soundfile
    ds = ds.cast_column("audio", Audio(decode=False))

    counts = {"real": 0, "fake": 0}
    target = args.per_class

    for row in ds:
        cls = label_to_class(row["label"], label_names)
        if counts[cls] >= target:
            if counts["real"] >= target and counts["fake"] >= target:
                break
            continue

        audio_info = row["audio"]
        raw_bytes = audio_info.get("bytes")
        raw_path = audio_info.get("path")

        try:
            if raw_bytes:
                signal, sr = sf.read(io.BytesIO(raw_bytes))
            elif raw_path and os.path.exists(raw_path):
                signal, sr = sf.read(raw_path)
            else:
                continue
        except Exception as err:
            print(f"  [skip] {err}")
            continue

        counts[cls] += 1
        out_dir = real_dir if cls == "real" else fake_dir
        out_path = os.path.join(out_dir, f"hf_{cls}_{counts[cls]:04d}.wav")
        sf.write(out_path, signal, sr)

        if (counts["real"] + counts["fake"]) % 50 == 0:
            print(f"  Saved {counts['real']} real / {counts['fake']} fake ...")

    print(f"\nDone! Saved {counts['real']} real files -> {real_dir}")
    print(f"Done! Saved {counts['fake']} fake files -> {fake_dir}")
    print("\nNext step: python train_model.py")


if __name__ == "__main__":
    main()
