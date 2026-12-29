import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
)
from tensorflow.keras import layers, models, callbacks

from config import Config
from audio_utils import (
    augment_signal,
    list_audio_files,
    mfcc_features_from_signal,
    preprocess_audio,
)


def compute_eer(y_true, y_prob):
    """Equal Error Rate (EER) where False Positive Rate == False Negative Rate."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    return round(eer, 4), fpr, tpr, float(auc(fpr, tpr))


def load_signals(dataset_dir):
    """Load preprocessed 2-second waveforms from dataset/real (0) and dataset/fake (1)."""
    signals, labels = [], []
    skipped = 0

    for label_name, label_val in (("real", 0), ("fake", 1)):
        folder = os.path.join(dataset_dir, label_name)
        files = list_audio_files(folder)
        if not files:
            raise FileNotFoundError(
                f"No audio files found in {folder}. Add WAV/MP3 samples before training."
            )
        print(f"Loading {len(files)} '{label_name}' files...")
        for path in files:
            try:
                signals.append(preprocess_audio(path))
                labels.append(label_val)
            except Exception as err:
                skipped += 1
                print(f"  [skip] {os.path.basename(path)}: {err}")

    if skipped:
        print(f"Skipped {skipped} unreadable file(s).")

    return signals, np.array(labels, dtype=np.int32)


def load_dataset(dataset_dir):
    """Return unaugmented MFCC+Delta+Delta2 arrays (used by evaluate_model.py)."""
    signals, y = load_signals(dataset_dir)
    X = np.array([mfcc_features_from_signal(s) for s in signals], dtype=np.float32)
    return X, y


def build_cnn(input_shape):
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.30),

            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.40),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plots(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    plot_path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved training curves to {plot_path}")


def main():
    os.makedirs(os.path.dirname(Config.MODEL_PATH), exist_ok=True)
    os.makedirs(Config.REPORTS_DIR, exist_ok=True)

    signals, y = load_signals(Config.DATASET_DIR)
    indices = np.arange(len(signals))

    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y
    )

    # Augment ONLY the training split so validation measures real unseen generalization
    rng = np.random.default_rng(42)
    X_train_list, y_train_list = [], []
    for i in train_idx:
        sig = signals[i]
        X_train_list.append(mfcc_features_from_signal(sig))
        y_train_list.append(y[i])
        X_train_list.append(mfcc_features_from_signal(augment_signal(sig, rng)))
        y_train_list.append(y[i])

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int32)

    X_val = np.array(
        [mfcc_features_from_signal(signals[i]) for i in val_idx],
        dtype=np.float32,
    )
    y_val = y[val_idx]

    print(
        f"Training samples (with noise/gain augmentation): {len(X_train)} | "
        f"Validation samples: {len(X_val)} | Feature shape: {X_train.shape[1:]}"
    )

    model = build_cnn(X_train.shape[1:])
    model.summary()

    cbs = [
        callbacks.ModelCheckpoint(
            Config.MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=32,
        callbacks=cbs,
    )

    save_training_plots(history, Config.REPORTS_DIR)

    best_model = models.load_model(Config.MODEL_PATH)
    probs = best_model.predict(X_val, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    eer, _, _, roc_auc = compute_eer(y_val, probs)

    metrics = {
        "accuracy": round(float(accuracy_score(y_val, preds)), 4),
        "precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_val, preds, zero_division=0)), 4),
        "eer": eer,
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": confusion_matrix(y_val, preds).tolist(),
        "val_samples": int(len(y_val)),
        "features": "MFCC + Delta + Delta-Delta (3ch)",
    }

    report_path = os.path.join(Config.REPORTS_DIR, "metrics.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nValidation Results:")
    print(f"EER (Equal Error Rate): {eer * 100:.2f}%  |  ROC-AUC: {roc_auc:.4f}")
    print(classification_report(y_val, preds, target_names=["Real", "Fake"], zero_division=0))
    print(f"Best model saved to: {Config.MODEL_PATH}")
    print(f"Metrics saved to:    {report_path}")


if __name__ == "__main__":
    main()
