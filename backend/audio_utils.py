import os
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import Config


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS
    )


def get_audio_duration(file_path):
    try:
        return round(float(librosa.get_duration(path=file_path)), 2)
    except Exception:
        signal, sr = librosa.load(file_path, sr=Config.SAMPLE_RATE, mono=True)
        return round(len(signal) / float(sr), 2)


def preprocess_audio(file_path):
    """Load an audio file, trim silence, boost high freqs, and fix length to 2s."""
    sr = Config.SAMPLE_RATE
    target_len = int(sr * Config.DURATION)

    signal, _ = librosa.load(file_path, sr=sr, mono=True)
    if signal.size == 0:
        raise ValueError("Audio file is empty or could not be decoded.")

    trimmed, _ = librosa.effects.trim(signal, top_db=25)
    if trimmed.size > sr * 0.2:
        signal = trimmed

    # Pre-emphasis brings out subtle high-frequency artifacts from vocoders
    signal = librosa.effects.preemphasis(signal, coef=0.97)

    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak

    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)), mode="constant")
    else:
        signal = signal[:target_len]

    return signal.astype(np.float32)


def _normalize(mat):
    return (mat - np.mean(mat)) / (np.std(mat) + 1e-6)


def mfcc_features_from_signal(signal):
    """Build a 3-channel (MFCC, Delta, Delta-Delta) tensor of shape (40, 126, 3).

    Using delta and delta-delta captures temporal speech transitions where
    voice-cloning vocoders often leave unnatural artifacts.
    """
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=Config.SAMPLE_RATE,
        n_mfcc=Config.N_MFCC,
        n_fft=Config.N_FFT,
        hop_length=Config.HOP_LENGTH,
    )

    frames = mfcc.shape[1]
    if frames < Config.MAX_FRAMES:
        mfcc = np.pad(mfcc, ((0, 0), (0, Config.MAX_FRAMES - frames)), mode="constant")
    elif frames > Config.MAX_FRAMES:
        mfcc = mfcc[:, : Config.MAX_FRAMES]

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    stacked = np.stack(
        [_normalize(mfcc), _normalize(delta), _normalize(delta2)],
        axis=-1,
    )
    return stacked.astype(np.float32)


def extract_mfcc(file_path):
    """Preprocess an audio file and return its (N_MFCC, MAX_FRAMES, 3) features."""
    return mfcc_features_from_signal(preprocess_audio(file_path))


def augment_signal(signal, rng):
    """Apply mild real-world perturbations (noise, volume jitter, shift) for robustness."""
    out = signal.copy()

    if rng.random() < 0.7:
        noise_std = rng.uniform(0.002, 0.015)
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)

    if rng.random() < 0.6:
        gain = rng.uniform(0.8, 1.2)
        out = out * gain

    if rng.random() < 0.5:
        max_shift = int(len(out) * 0.1)
        shift = int(rng.integers(-max_shift, max_shift + 1))
        out = np.roll(out, shift)

    peak = np.max(np.abs(out))
    if peak > 1.0:
        out = out / peak

    return out.astype(np.float32)


def save_mfcc_plot(file_path, out_path):
    """Generate a dark-themed MFCC heatmap image for the Analysis/Result views."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    signal, sr = librosa.load(file_path, sr=Config.SAMPLE_RATE, mono=True, duration=30.0)
    if signal.size == 0:
        return None

    mfcc = librosa.feature.mfcc(
        y=signal, sr=sr, n_mfcc=Config.N_MFCC, n_fft=Config.N_FFT, hop_length=Config.HOP_LENGTH
    )
    duration = max(len(signal) / float(sr), 0.1)

    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=130)
    fig.patch.set_facecolor("#0b162c")
    ax.set_facecolor("#0b162c")

    ax.imshow(
        mfcc,
        aspect="auto",
        origin="lower",
        cmap="turbo",
        extent=[0, duration, 0, Config.N_MFCC],
    )
    ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("MFCC", color="#94a3b8", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")

    fig.tight_layout(pad=0.6)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def list_audio_files(folder):
    if not os.path.isdir(folder):
        return []
    files = []
    for name in sorted(os.listdir(folder)):
        full_path = os.path.join(folder, name)
        if os.path.isfile(full_path) and allowed_file(name):
            files.append(full_path)
    return files
