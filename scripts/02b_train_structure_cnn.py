"""Train a structure-aware, color-invariant CNN variant without modifying the baseline checkpoint."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import keras
import pandas as pd

from src.data.loader import create_batch_sequence, load_split_uint8_arrays
from src.models.cnn import compile_custom_cnn, get_model_parameter_counts
from src.utils.config_loader import load_config, resolve_path
from src.utils.reproducibility import set_global_seed
from src.visualization.training_plots import save_training_curves


def _format_duration(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    total_sec = int(round(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class _EpochLogger(keras.callbacks.Callback):
    """Log each completed epoch's duration and metrics immediately."""

    def __init__(self) -> None:
        super().__init__()
        self.epoch_start: float = 0.0
        self.epoch_durations: List[float] = []

    def on_epoch_begin(self, epoch: int, logs: Dict[str, Any] | None = None) -> None:
        self.epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] | None = None) -> None:
        elapsed = time.perf_counter() - self.epoch_start
        self.epoch_durations.append(elapsed)
        logs = logs or {}
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        print(
            f"[Structure Epoch {epoch + 1:02d}] "
            f"loss={logs.get('loss', float('nan')):.4f} "
            f"acc={logs.get('accuracy', float('nan')):.4f} | "
            f"val_loss={logs.get('val_loss', float('nan')):.4f} "
            f"val_acc={logs.get('val_accuracy', float('nan')):.4f} | "
            f"lr={lr:.2e} | time={elapsed:.1f}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train structure-aware color-invariant CNN variant.")
    parser.add_argument("--epochs", type=int, default=15, help="Max adaptation epochs.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate for structure adaptation.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_global_seed(seed, configure_tensorflow=True)

    ds_cfg = cfg["dataset"]
    train_cfg = cfg["training"]
    image_size = (int(ds_cfg["image_size"][0]), int(ds_cfg["image_size"][1]))
    classes = list(ds_cfg["classes"])
    num_classes = len(classes)
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg["batch_size"])

    manifest_path = resolve_path(cfg["paths"]["splits_manifest"])
    base_ckpt_path = resolve_path(cfg["paths"]["model_checkpoint"])
    struct_best_path = base_ckpt_path.parent / "best_flower_cnn_structure.keras"
    struct_final_path = base_ckpt_path.parent / "final_flower_cnn_structure.keras"
    history_csv_path = resolve_path("results/training_history_structure.csv")
    summary_json_path = resolve_path("results/training_summary_structure.json")
    curves_fig_path = resolve_path(cfg["paths"]["figures_dir"]) / "training_curves_structure.png"

    if not base_ckpt_path.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {base_ckpt_path}")

    print("Loading train and val splits (test split strictly untouched)...", flush=True)
    x_train, y_train, train_df = load_split_uint8_arrays(manifest_path, "train", image_size)
    x_val, y_val, val_df = load_split_uint8_arrays(manifest_path, "val", image_size)
    assert set(train_df["split"].unique()) == {"train"}
    assert set(val_df["split"].unique()) == {"val"}
    assert set(train_df["sha256"]).isdisjoint(set(val_df["sha256"]))
    gc.collect()

    struct_aug_cfg = {
        **train_cfg["augmentation"],
        "enabled": True,
        "train_only": True,
        "color_invariance": True,
        "grayscale_prob": 0.0,
        "hue_shift_prob": 0.50,
        "hue_max_delta": 15,
        "sat_range": [0.70, 1.30],
        "val_range": [0.85, 1.15],
        "patch_erase_prob": 0.35,
        "patch_erase_scale": [0.12, 0.18],
    }

    train_seq = create_batch_sequence(
        images_uint8=x_train,
        labels=y_train,
        batch_size=batch_size,
        shuffle=True,
        augmentation_cfg=struct_aug_cfg,
        seed=seed + 100,
    )
    val_seq = create_batch_sequence(
        images_uint8=x_val,
        labels=y_val,
        batch_size=batch_size,
        shuffle=False,
        augmentation_cfg=None,
        seed=seed,
    )

    print(f"Initializing from preserved baseline {base_ckpt_path} (read-only)...", flush=True)
    model = keras.models.load_model(str(base_ckpt_path))
    compile_custom_cnn(model, learning_rate=float(args.lr))
    param_counts = get_model_parameter_counts(model)

    epoch_logger = _EpochLogger()
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(struct_best_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=6,
            restore_best_weights=False,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1.0e-6,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_csv_path), append=False),
        epoch_logger,
    ]

    print(
        f"Starting balanced RGB Color + Structure adaptation: epochs={args.epochs}, batch_size={batch_size}, "
        f"lr={args.lr}, grayscale_prob=0.0, hue_shift_prob=0.50 (±15), sat_range=[0.70, 1.30], "
        f"val_range=[0.85, 1.15], patch_erase_prob=0.35 ([0.12, 0.18])",
        flush=True,
    )
    t0 = time.perf_counter()
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=int(args.epochs),
        callbacks=callbacks,
        verbose=0,
    )
    duration = time.perf_counter() - t0
    model.save(str(struct_final_path))

    hist_dict = history.history
    epochs_completed = len(hist_dict["loss"])
    lr_values = hist_dict.get("learning_rate", hist_dict.get("lr", []))
    history_df = pd.DataFrame(
        {
            "epoch": list(range(1, epochs_completed + 1)),
            "loss": [float(v) for v in hist_dict["loss"]],
            "accuracy": [float(v) for v in hist_dict["accuracy"]],
            "val_loss": [float(v) for v in hist_dict["val_loss"]],
            "val_accuracy": [float(v) for v in hist_dict["val_accuracy"]],
            "learning_rate": [float(v) for v in lr_values],
            "epoch_duration_sec": [round(float(d), 2) for d in epoch_logger.epoch_durations],
        }
    )
    history_df.to_csv(history_csv_path, index=False)

    best_loss_row = history_df.iloc[int(history_df["val_loss"].idxmin())]
    best_acc_row = history_df.iloc[int(history_df["val_accuracy"].idxmax())]
    save_training_curves(
        history_df=history_df,
        output_path=curves_fig_path,
        best_epoch_1based=int(best_loss_row["epoch"]),
    )

    summary = {
        "variant": "balanced_rgb_color_plus_structure",
        "initialized_from": base_ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        "pretrained_external": False,
        "parameters": param_counts,
        "augmentation": struct_aug_cfg,
        "results": {
            "epochs_completed": epochs_completed,
            "training_duration_seconds": round(float(duration), 2),
            "training_duration_formatted": _format_duration(duration),
            "best_val_loss_epoch": int(best_loss_row["epoch"]),
            "best_val_loss": float(best_loss_row["val_loss"]),
            "val_accuracy_at_best_val_loss": float(best_loss_row["val_accuracy"]),
            "best_val_accuracy_epoch": int(best_acc_row["epoch"]),
            "best_val_accuracy": float(best_acc_row["val_accuracy"]),
        },
        "artifacts": {
            "best_checkpoint": struct_best_path.relative_to(PROJECT_ROOT).as_posix(),
            "final_model": struct_final_path.relative_to(PROJECT_ROOT).as_posix(),
            "training_history": history_csv_path.relative_to(PROJECT_ROOT).as_posix(),
            "training_curves": curves_fig_path.relative_to(PROJECT_ROOT).as_posix(),
        },
        "test_split_touched": False,
    }
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== STRUCTURE-AWARE TRAINING COMPLETE ===", flush=True)
    print(f"Epochs: {epochs_completed}/{args.epochs} | Duration: {_format_duration(duration)}", flush=True)
    print(
        f"Best val_loss: {best_loss_row['val_loss']:.4f} "
        f"(val_acc={best_loss_row['val_accuracy']:.4f}) at epoch {int(best_loss_row['epoch'])}",
        flush=True,
    )
    print(f"Saved best structure checkpoint: {struct_best_path}", flush=True)


if __name__ == "__main__":
    main()
