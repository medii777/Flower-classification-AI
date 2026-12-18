"""Plot training and validation accuracy/loss curves from real training history."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_training_curves(
    history_df: pd.DataFrame,
    output_path: Path,
    best_epoch_1based: int,
) -> None:
    """Plot accuracy and loss curves across epochs and highlight best validation-loss epoch."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    # Accuracy curve
    ax_acc = axes[0]
    ax_acc.plot(epochs, history_df["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    ax_acc.plot(epochs, history_df["val_accuracy"], label="Val Accuracy", marker="s", markersize=3)
    ax_acc.axvline(best_epoch_1based, color="gray", linestyle="--", alpha=0.7, label=f"Best Val Loss (Epoch {best_epoch_1based})")
    ax_acc.set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.02)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(loc="lower right")

    # Loss curve
    ax_loss = axes[1]
    ax_loss.plot(epochs, history_df["loss"], label="Train Loss", marker="o", markersize=3)
    ax_loss.plot(epochs, history_df["val_loss"], label="Val Loss", marker="s", markersize=3)
    ax_loss.axvline(best_epoch_1based, color="gray", linestyle="--", alpha=0.7, label=f"Best Val Loss (Epoch {best_epoch_1based})")
    ax_loss.set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Sparse Categorical Cross-Entropy")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="upper right")

    fig.suptitle("Custom CNN (From Scratch) — Training History on Unfiltered TF Flowers", fontsize=13, fontweight="bold")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
