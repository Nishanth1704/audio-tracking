"""
Compares traditional ML classifiers (Logistic Regression, SVM, Random Forest)
against the proposed 3-channel CNN (MFCC + Delta + Delta-Delta) on the exact
same validation split, reporting Accuracy, F1-Score, and Equal Error Rate (EER).
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tensorflow.keras.models import load_model

from config import Config
from train_model import compute_eer, load_dataset


def pool_features(X):
    """Mean + std pooling over time so classical ML models can consume (40, 126, 3)."""
    means = X.mean(axis=2)  # (N, 40, 3)
    stds = X.std(axis=2)    # (N, 40, 3)
    return np.concatenate([means, stds], axis=1).reshape(len(X), -1)


def main():
    if not os.path.exists(Config.MODEL_PATH):
        raise FileNotFoundError(
            f"CNN model not found at {Config.MODEL_PATH}. Run 'python train_model.py' first."
        )

    X, y = load_dataset(Config.DATASET_DIR)
    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

    X_tr_ml = pool_features(X[train_idx])
    X_va_ml = pool_features(X[val_idx])
    y_tr, y_va = y[train_idx], y[val_idx]

    baselines = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    results = []
    for name, clf in baselines.items():
        clf.fit(X_tr_ml, y_tr)
        probs = clf.predict_proba(X_va_ml)[:, 1]
        preds = (probs >= 0.5).astype(int)
        eer, _, _, _ = compute_eer(y_va, probs)
        results.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y_va, preds)) * 100, 2),
                "f1": round(float(f1_score(y_va, preds, zero_division=0)) * 100, 2),
                "eer": round(eer * 100, 2),
            }
        )

    cnn = load_model(Config.MODEL_PATH)
    cnn_probs = cnn.predict(X[val_idx], verbose=0).ravel()
    cnn_preds = (cnn_probs >= 0.5).astype(int)
    cnn_eer, _, _, _ = compute_eer(y_va, cnn_probs)
    results.append(
        {
            "model": "Proposed CNN\n(MFCC+Δ+Δ²)",
            "accuracy": round(float(accuracy_score(y_va, cnn_preds)) * 100, 2),
            "f1": round(float(f1_score(y_va, cnn_preds, zero_division=0)) * 100, 2),
            "eer": round(cnn_eer * 100, 2),
        }
    )

    print("\n=== Baseline ML vs Proposed CNN (Same Validation Split) ===")
    print(f"{'Model':<26} {'Accuracy':>10} {'F1-Score':>10} {'EER (lower=better)':>20}")
    for r in results:
        label = r["model"].replace("\n", " ")
        print(f"{label:<26} {r['accuracy']:>9.2f}% {r['f1']:>9.2f}% {r['eer']:>19.2f}%")

    os.makedirs(Config.REPORTS_DIR, exist_ok=True)
    json_path = os.path.join(Config.REPORTS_DIR, "comparison.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    names = [r["model"] for r in results]
    accs = [r["accuracy"] for r in results]
    eers = [r["eer"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    bars1 = axes[0].bar(names, accs, color=["#64748b", "#64748b", "#64748b", "#1683ff"])
    axes[0].set_title("Accuracy (%) — Higher is Better")
    axes[0].set_ylim(0, 108)
    axes[0].bar_label(bars1, fmt="%.1f%%", padding=3, fontsize=8)
    axes[0].tick_params(axis="x", labelsize=8)

    bars2 = axes[1].bar(names, eers, color=["#64748b", "#64748b", "#64748b", "#16c76d"])
    axes[1].set_title("Equal Error Rate (%) — Lower is Better")
    axes[1].set_ylim(0, max(eers + [10]) * 1.25)
    axes[1].bar_label(bars2, fmt="%.1f%%", padding=3, fontsize=8)
    axes[1].tick_params(axis="x", labelsize=8)

    fig.tight_layout()
    chart_path = os.path.join(Config.REPORTS_DIR, "model_comparison.png")
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(f"\nSaved comparison chart: {chart_path}")
    print(f"Saved comparison JSON:  {json_path}")


if __name__ == "__main__":
    main()
