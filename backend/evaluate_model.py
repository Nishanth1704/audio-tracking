import os
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from tensorflow.keras.models import load_model

from config import Config
from train_model import compute_eer, load_dataset


def plot_confusion_matrix(cm, out_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = ["Real", "Fake"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(fpr, tpr, roc_auc, eer, out_path):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(fpr, tpr, color="#1683ff", lw=2, label=f"ROC (AUC = {roc_auc:.3f}, EER = {eer*100:.2f}%)")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — SpeakSafe CNN")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained SpeakSafe CNN model.")
    parser.add_argument(
        "--dataset",
        default=Config.DATASET_DIR,
        help="Folder containing 'real' and 'fake' subdirectories (default: dataset/)",
    )
    args = parser.parse_args()

    if not os.path.exists(Config.MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {Config.MODEL_PATH}. Run 'python train_model.py' first."
        )

    model = load_model(Config.MODEL_PATH)
    X, y = load_dataset(args.dataset)

    probs = model.predict(X, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)

    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    eer, fpr, tpr, roc_auc = compute_eer(y, probs)
    cm = confusion_matrix(y, preds)

    print("\n--- Evaluation Summary ---")
    print(f"Samples   : {len(y)}")
    print(f"Accuracy  : {acc * 100:.2f}%")
    print(f"Precision : {prec * 100:.2f}%")
    print(f"Recall    : {rec * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print(f"EER       : {eer * 100:.2f}%")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print("\n" + classification_report(y, preds, target_names=["Real", "Fake"], zero_division=0))

    os.makedirs(Config.REPORTS_DIR, exist_ok=True)
    cm_path = os.path.join(Config.REPORTS_DIR, "confusion_matrix.png")
    roc_path = os.path.join(Config.REPORTS_DIR, "roc_curve.png")
    plot_confusion_matrix(cm, cm_path)
    plot_roc_curve(fpr, tpr, roc_auc, eer, roc_path)
    print(f"Confusion matrix saved to: {cm_path}")
    print(f"ROC curve saved to:        {roc_path}")


if __name__ == "__main__":
    main()
