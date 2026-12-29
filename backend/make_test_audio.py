"""
Quick helper to generate temporary WAV clips ONLY for testing the
SpeakSafe pipeline (train -> upload -> MFCC plot -> result -> history).

Do NOT use these for final project accuracy or viva results.
Replace them with real Kaggle Fake-or-Real (FoR) audio files later.
"""
import os
import numpy as np
import soundfile as sf

from config import Config


def make_clip(kind, seed, sr=Config.SAMPLE_RATE, duration=Config.DURATION):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    if kind == "real":
        # Smooth low-order harmonic waves with gentle pitch/volume variation
        f0 = rng.uniform(110, 220)
        sig = (
            0.5 * np.sin(2 * np.pi * f0 * t)
            + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.12 * np.sin(2 * np.pi * 3 * f0 * t)
        )
        envelope = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(1.5, 3.5) * t)
        noise = rng.normal(0, 0.015, size=t.shape)
        sig = sig * envelope + noise
    else:
        # Synthetic high-frequency harmonics + slight robotic modulation
        f0 = rng.uniform(260, 420)
        mod = np.sin(2 * np.pi * rng.uniform(18, 35) * t)
        sig = (
            0.4 * np.sin(2 * np.pi * f0 * t + 0.6 * mod)
            + 0.28 * np.sin(2 * np.pi * rng.uniform(1800, 3200) * t)
            + 0.2 * np.sign(np.sin(2 * np.pi * f0 * t))
        )
        sig += rng.normal(0, 0.06, size=t.shape)

    sig = sig / (np.max(np.abs(sig)) + 1e-6) * 0.85
    return sig.astype(np.float32)


def main(per_class=20):
    sr = Config.SAMPLE_RATE
    for idx, kind in enumerate(("real", "fake")):
        folder = os.path.join(Config.DATASET_DIR, kind)
        os.makedirs(folder, exist_ok=True)
        existing = [f for f in os.listdir(folder) if f.lower().endswith((".wav", ".mp3"))]
        if existing:
            print(f"[skip] {folder} already has {len(existing)} audio file(s).")
            continue
        for i in range(per_class):
            wav = make_clip(kind, seed=idx * 1000 + i, sr=sr)
            out = os.path.join(folder, f"test_{kind}_{i + 1:02d}.wav")
            sf.write(out, wav, sr)
        print(f"Created {per_class} test WAV files in {folder}")


if __name__ == "__main__":
    main()
