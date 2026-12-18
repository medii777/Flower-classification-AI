"""Train the custom scratch CNN on unfiltered TF Flowers train/val splits."""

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
from src.models.cnn import (
    build_custom_cnn,
    compile_custom_cnn,
    get_model_parameter_counts,
)
from src.utils.config_loader import load_config, resolve_path
from src.utils.reproducibility import set_global_seed
from src.visualization.training_plots import save_training_curves


def _format_duration(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    total_sec = int(round(seconds))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class _ResumableEarlyStopping(keras.callbacks.EarlyStopping):
    """EarlyStopping that can restore best, best_epoch, and wait across resumed runs."""

    def __init__(self, resume_state: Dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._resume_state = resume_state

    def on_train_begin(self, logs: Dict[str, Any] | None = None) -> None:
        super().on_train_begin(logs=logs)
        if self._resume_state:
            self.best = float(self._resume_state["best"])
            self.best_epoch = int(self._resume_state["best_epoch"])
            self.wait = int(self._resume_state["wait"])


class _ResumableReduceLROnPlateau(keras.callbacks.ReduceLROnPlateau):
    """ReduceLROnPlateau that can restore best, wait, and cooldown_counter across runs."""

    def __init__(self, resume_state: Dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._resume_state = resume_state

    def on_train_begin(self, logs: Dict[str, Any] | None = None) -> None:
        super().on_train_begin(logs=logs)
        if self._resume_state:
            self.best = float(self._resume_state["best"])
            self.wait = int(self._resume_state["wait"])
            self.cooldown_counter = int(self._resume_state.get("cooldown_counter", 0))


class _EpochMonitorCallback(keras.callbacks.Callback):
    """Track per-epoch wall-clock duration, flush progress logs, and save resume state."""

    def __init__(
        self,
        resume_state_path: Path,
        early_stopping_cb: _ResumableEarlyStopping,
        reduce_lr_cb: _ResumableReduceLROnPlateau,
        prior_durations: List[float] | None = None,
    ) -> None:
        super().__init__()
        self.epoch_start: float = 0.0
        self.epoch_durations: List[float] = []
        self.all_durations: List[float] = list(prior_durations or [])
        self.resume_state_path = resume_state_path
        self.early_stopping_cb = early_stopping_cb
        self.reduce_lr_cb = reduce_lr_cb

    def on_epoch_begin(self, epoch: int, logs: Dict[str, Any] | None = None) -> None:
        self.epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] | None = None) -> None:
        elapsed = time.perf_counter() - self.epoch_start
        self.epoch_durations.append(elapsed)
        self.all_durations.append(round(elapsed, 2))
        logs = logs or {}
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        iters = int(keras.ops.convert_to_numpy(self.model.optimizer.iterations))
        state = {
            "last_completed_epoch": int(epoch + 1),
            "last_completed_epoch_0based": int(epoch),
            "optimizer_iterations": iters,
            "current_learning_rate": lr,
            "best_val_loss": float(self.early_stopping_cb.best)
            if self.early_stopping_cb.best is not None
            else float(logs.get("val_loss", float("inf"))),
            "early_stopping": {
                "patience": int(self.early_stopping_cb.patience),
                "best": float(self.early_stopping_cb.best)
                if self.early_stopping_cb.best is not None
                else None,
                "best_epoch": int(self.early_stopping_cb.best_epoch),
                "wait": int(self.early_stopping_cb.wait),
            },
            "reduce_lr": {
                "patience": int(self.reduce_lr_cb.patience),
                "factor": float(self.reduce_lr_cb.factor),
                "min_lr": float(self.reduce_lr_cb.min_lr),
                "best": float(self.reduce_lr_cb.best)
                if self.reduce_lr_cb.best is not None
                else None,
                "wait": int(self.reduce_lr_cb.wait),
                "cooldown_counter": int(self.reduce_lr_cb.cooldown_counter),
            },
            "epoch_durations_sec": self.all_durations,
        }
        self.resume_state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.resume_state_path.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)
        print(
            f"[Epoch {epoch + 1:02d}] "
            f"loss={logs.get('loss', float('nan')):.4f} "
            f"acc={logs.get('accuracy', float('nan')):.4f} | "
            f"val_loss={logs.get('val_loss', float('nan')):.4f} "
            f"val_acc={logs.get('val_accuracy', float('nan')):.4f} | "
            f"lr={lr:.2e} | time={elapsed:.1f}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom scratch CNN on TF Flowers.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs from config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size from config.")
    parser.add_argument(
        "--resume-from-latest",
        action="store_true",
        help="Resume training from models/latest_flower_cnn.keras and models/training_resume_state.json.",
    )
    parser.add_argument(
        "--resume-from-best",
        action="store_true",
        help="Resume training from saved best checkpoint and prior training_history.csv.",
    )
    parser.add_argument(
        "--prior-durations",
        type=str,
        default="",
        help="Comma-separated observed epoch durations (seconds) for prior resumed epochs.",
    )
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_global_seed(seed, configure_tensorflow=True)

    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    image_size = (int(ds_cfg["image_size"][0]), int(ds_cfg["image_size"][1]))
    channels = int(ds_cfg["channels"])
    classes = list(ds_cfg["classes"])
    num_classes = len(classes)

    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg["batch_size"])
    epochs = int(args.epochs if args.epochs is not None else train_cfg["epochs"])
    learning_rate = float(train_cfg["learning_rate"])

    manifest_path = resolve_path(cfg["paths"]["splits_manifest"])
    best_ckpt_path = resolve_path(cfg["paths"]["model_checkpoint"])
    final_model_path = resolve_path(cfg["paths"]["final_model"])
    latest_ckpt_path = best_ckpt_path.parent / "latest_flower_cnn.keras"
    resume_state_path = best_ckpt_path.parent / "training_resume_state.json"
    history_csv_path = resolve_path(cfg["paths"]["training_history"])
    summary_json_path = resolve_path(cfg["paths"]["training_summary"])
    curves_fig_path = resolve_path(cfg["paths"]["figures_dir"]) / "training_curves.png"

    best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    final_model_path.parent.mkdir(parents=True, exist_ok=True)
    history_csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading train and validation splits (unfiltered original images; test split untouched)...", flush=True)
    x_train, y_train, train_df = load_split_uint8_arrays(manifest_path, "train", image_size)
    x_val, y_val, val_df = load_split_uint8_arrays(manifest_path, "val", image_size)

    assert set(train_df["split"].unique()) == {"train"}
    assert set(val_df["split"].unique()) == {"val"}
    assert set(train_df["sha256"]).isdisjoint(set(val_df["sha256"]))
    assert len(set(train_df["label"])) == num_classes and len(set(val_df["label"])) == num_classes

    print(
        f"Loaded train={len(x_train)} ({x_train.nbytes / (1024 ** 2):.1f} MB uint8), "
        f"val={len(x_val)} ({x_val.nbytes / (1024 ** 2):.1f} MB uint8).",
        flush=True,
    )
    gc.collect()

    aug_cfg = train_cfg["augmentation"]
    if not aug_cfg.get("train_only", True):
        raise ValueError("augmentation.train_only must be true.")

    train_seq = create_batch_sequence(
        images_uint8=x_train,
        labels=y_train,
        batch_size=batch_size,
        shuffle=True,
        augmentation_cfg=aug_cfg,
        seed=seed,
    )
    val_seq = create_batch_sequence(
        images_uint8=x_val,
        labels=y_val,
        batch_size=batch_size,
        shuffle=False,
        augmentation_cfg=None,
        seed=seed,
    )

    initial_epoch = 0
    prior_history_df = pd.DataFrame()
    initial_best_val_loss = None
    prior_durations: List[float] = []
    es_resume_state: Dict[str, Any] | None = None
    rlr_resume_state: Dict[str, Any] | None = None
    resuming = bool(args.resume_from_latest or args.resume_from_best)

    if args.resume_from_latest:
        if not latest_ckpt_path.exists() or not resume_state_path.exists() or not history_csv_path.exists():
            raise FileNotFoundError(
                "Cannot resume from latest: missing latest_flower_cnn.keras, training_resume_state.json, or training_history.csv."
            )
        resume_state = json.loads(resume_state_path.read_text(encoding="utf-8"))
        model = keras.models.load_model(str(latest_ckpt_path))
        initial_epoch = int(resume_state["last_completed_epoch"])
        batches_per_epoch = len(train_seq)
        iters = int(keras.ops.convert_to_numpy(model.optimizer.iterations))
        expected_iters = initial_epoch * batches_per_epoch
        if iters != expected_iters:
            raise ValueError(f"Checkpoint iterations ({iters}) != expected ({expected_iters}).")

        target_lr = float(resume_state["current_learning_rate"])
        model.optimizer.learning_rate.assign(target_lr)

        raw_hist = pd.read_csv(history_csv_path)
        prior_history_df = raw_hist[raw_hist["epoch"] < initial_epoch].copy().reset_index(drop=True)
        if len(prior_history_df) != initial_epoch:
            raise ValueError(
                f"Expected {initial_epoch} prior epochs in {history_csv_path}, found {len(prior_history_df)}."
            )
        prior_history_df.to_csv(history_csv_path, index=False)
        initial_best_val_loss = float(resume_state["best_val_loss"])
        prior_durations = [float(d) for d in resume_state["epoch_durations_sec"]]
        es_resume_state = resume_state["early_stopping"]
        rlr_resume_state = resume_state["reduce_lr"]

        train_seq.epoch = initial_epoch
        train_seq._shuffle_indices()
        print(
            f"Resuming from {latest_ckpt_path} at epoch {initial_epoch + 1} (completed={initial_epoch}, "
            f"iterations={iters}, best_val_loss={initial_best_val_loss:.5f}, lr={target_lr:.2e}, "
            f"EarlyStopping wait={es_resume_state['wait']}/{es_resume_state['patience']}, "
            f"ReduceLR wait={rlr_resume_state['wait']}/{rlr_resume_state['patience']}).",
            flush=True,
        )
    elif args.resume_from_best:
        if not best_ckpt_path.exists() or not history_csv_path.exists():
            raise FileNotFoundError("Cannot resume: missing best checkpoint or training_history.csv.")
        model = keras.models.load_model(str(best_ckpt_path))
        batches_per_epoch = len(train_seq)
        iters = int(keras.ops.convert_to_numpy(model.optimizer.iterations))
        if iters % batches_per_epoch != 0:
            raise ValueError(f"Checkpoint iterations ({iters}) not aligned with batches/epoch ({batches_per_epoch}).")
        initial_epoch = iters // batches_per_epoch
        raw_hist = pd.read_csv(history_csv_path)
        prior_history_df = raw_hist[raw_hist["epoch"] < initial_epoch].copy().reset_index(drop=True)
        if len(prior_history_df) != initial_epoch:
            raise ValueError(
                f"Expected {initial_epoch} prior epochs in {history_csv_path}, found {len(prior_history_df)}."
            )
        prior_history_df.to_csv(history_csv_path, index=False)
        initial_best_val_loss = float(prior_history_df["val_loss"].min())
        train_seq.epoch = initial_epoch
        train_seq._shuffle_indices()
        if args.prior_durations.strip():
            prior_durations = [float(v.strip()) for v in args.prior_durations.split(",") if v.strip()]
            if len(prior_durations) != initial_epoch:
                raise ValueError(
                    f"--prior-durations count ({len(prior_durations)}) must match initial_epoch ({initial_epoch})."
                )
        else:
            prior_durations = [float("nan")] * initial_epoch
        print(
            f"Resuming from {best_ckpt_path} at initial_epoch={initial_epoch} "
            f"(iterations={iters}, prior best val_loss={initial_best_val_loss:.5f}, "
            f"lr={float(keras.ops.convert_to_numpy(model.optimizer.learning_rate)):.2e}).",
            flush=True,
        )
    else:
        model = build_custom_cnn(
            input_shape=(image_size[0], image_size[1], channels),
            num_classes=num_classes,
            model_cfg=model_cfg,
        )
        compile_custom_cnn(model, learning_rate=learning_rate)

    param_counts = get_model_parameter_counts(model)
    print("\n=== CUSTOM CNN ARCHITECTURE (FROM SCRATCH) ===", flush=True)
    model.summary()
    print(f"Parameter counts: {param_counts}", flush=True)

    early_stopping_cb = _ResumableEarlyStopping(
        resume_state=es_resume_state,
        monitor="val_loss",
        mode="min",
        patience=int(train_cfg["early_stopping_patience"]),
        restore_best_weights=False,
        verbose=1,
    )
    reduce_lr_cb = _ResumableReduceLROnPlateau(
        resume_state=rlr_resume_state,
        monitor="val_loss",
        mode="min",
        factor=float(train_cfg["reduce_lr_factor"]),
        patience=int(train_cfg["reduce_lr_patience"]),
        min_lr=float(train_cfg["min_lr"]),
        verbose=1,
    )
    epoch_monitor = _EpochMonitorCallback(
        resume_state_path=resume_state_path,
        early_stopping_cb=early_stopping_cb,
        reduce_lr_cb=reduce_lr_cb,
        prior_durations=prior_durations,
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_ckpt_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            initial_value_threshold=initial_best_val_loss,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(latest_ckpt_path),
            save_best_only=False,
            verbose=0,
        ),
        early_stopping_cb,
        reduce_lr_cb,
        keras.callbacks.CSVLogger(str(history_csv_path), append=resuming),
        epoch_monitor,
    ]

    print(
        f"\nStarting training from scratch: initial_epoch={initial_epoch}, max_epochs={epochs}, "
        f"batch_size={batch_size}, lr={float(keras.ops.convert_to_numpy(model.optimizer.learning_rate))}, seed={seed}",
        flush=True,
    )
    t_start = time.perf_counter()
    history = model.fit(
        train_seq,
        validation_data=val_seq,
        initial_epoch=initial_epoch,
        epochs=epochs,
        callbacks=callbacks,
        verbose=0,
    )
    session_duration = time.perf_counter() - t_start

    # Save final trained model state at end of training
    model.save(str(final_model_path))

    # Build clean 1-indexed training history DataFrame combining prior + new epochs
    hist_dict = history.history
    new_epochs_count = len(hist_dict["loss"])
    lr_values = hist_dict.get("learning_rate", hist_dict.get("lr", []))

    new_history_df = pd.DataFrame(
        {
            "epoch": list(range(initial_epoch + 1, initial_epoch + new_epochs_count + 1)),
            "loss": [float(v) for v in hist_dict["loss"]],
            "accuracy": [float(v) for v in hist_dict["accuracy"]],
            "val_loss": [float(v) for v in hist_dict["val_loss"]],
            "val_accuracy": [float(v) for v in hist_dict["val_accuracy"]],
            "learning_rate": [float(v) for v in lr_values],
            "epoch_duration_sec": [round(float(d), 2) for d in epoch_monitor.epoch_durations],
        }
    )

    if resuming and not prior_history_df.empty:
        prior_clean_df = pd.DataFrame(
            {
                "epoch": (prior_history_df["epoch"].astype(int) + 1).tolist(),
                "loss": prior_history_df["loss"].astype(float).tolist(),
                "accuracy": prior_history_df["accuracy"].astype(float).tolist(),
                "val_loss": prior_history_df["val_loss"].astype(float).tolist(),
                "val_accuracy": prior_history_df["val_accuracy"].astype(float).tolist(),
                "learning_rate": prior_history_df["learning_rate"].astype(float).tolist(),
                "epoch_duration_sec": [round(float(d), 2) for d in prior_durations],
            }
        )
        history_df = pd.concat([prior_clean_df, new_history_df], ignore_index=True)
    else:
        history_df = new_history_df

    history_df.to_csv(history_csv_path, index=False)
    epochs_completed = len(history_df)
    prior_sum = sum(d for d in prior_durations if pd.notna(d))
    total_duration = float(prior_sum) + float(session_duration)

    best_loss_idx = int(history_df["val_loss"].idxmin())
    best_acc_idx = int(history_df["val_accuracy"].idxmax())
    best_val_loss_row = history_df.iloc[best_loss_idx]
    best_val_acc_row = history_df.iloc[best_acc_idx]
    final_row = history_df.iloc[-1]

    # Plot training/validation accuracy and loss curves
    save_training_curves(
        history_df=history_df,
        output_path=curves_fig_path,
        best_epoch_1based=int(best_val_loss_row["epoch"]),
    )

    # Verify saved best checkpoint loads cleanly
    loaded_best = keras.models.load_model(str(best_ckpt_path))
    if len(loaded_best.trainable_weights) != len(model.trainable_weights):
        raise RuntimeError("Saved best checkpoint weight count mismatch.")

    summary: Dict[str, Any] = {
        "architecture": model_cfg["architecture"],
        "pretrained": False,
        "input_shape": [image_size[0], image_size[1], channels],
        "num_classes": num_classes,
        "classes": classes,
        "conv_blocks": model_cfg["conv_blocks"],
        "dense_units": int(model_cfg["dense_units"]),
        "head_dropout": float(model_cfg["head_dropout"]),
        "gradcam_target_layer": model_cfg["gradcam_target_layer"],
        "parameters": param_counts,
        "training_config": {
            "seed": seed,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "optimizer": "Adam",
            "initial_learning_rate": learning_rate,
            "loss": "sparse_categorical_crossentropy",
            "early_stopping_patience": int(train_cfg["early_stopping_patience"]),
            "reduce_lr_patience": int(train_cfg["reduce_lr_patience"]),
            "reduce_lr_factor": float(train_cfg["reduce_lr_factor"]),
            "min_lr": float(train_cfg["min_lr"]),
            "augmentation": aug_cfg,
            "train_samples": int(len(x_train)),
            "val_samples": int(len(x_val)),
        },
        "results": {
            "epochs_completed": epochs_completed,
            "resumed_from_epoch": initial_epoch if args.resume_from_best else 0,
            "early_stopped": epochs_completed < epochs,
            "resumed_session_duration_seconds": round(float(session_duration), 2),
            "training_duration_seconds": round(float(total_duration), 2),
            "training_duration_formatted": _format_duration(total_duration),
            "best_val_loss_epoch": int(best_val_loss_row["epoch"]),
            "best_val_loss": float(best_val_loss_row["val_loss"]),
            "val_accuracy_at_best_val_loss": float(best_val_loss_row["val_accuracy"]),
            "best_val_accuracy_epoch": int(best_val_acc_row["epoch"]),
            "best_val_accuracy": float(best_val_acc_row["val_accuracy"]),
            "val_loss_at_best_val_accuracy": float(best_val_acc_row["val_loss"]),
            "final_epoch": int(final_row["epoch"]),
            "final_train_loss": float(final_row["loss"]),
            "final_train_accuracy": float(final_row["accuracy"]),
            "final_val_loss": float(final_row["val_loss"]),
            "final_val_accuracy": float(final_row["val_accuracy"]),
        },
        "artifacts": {
            "best_checkpoint": best_ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
            "final_model": final_model_path.relative_to(PROJECT_ROOT).as_posix(),
            "latest_checkpoint": latest_ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
            "training_history": history_csv_path.relative_to(PROJECT_ROOT).as_posix(),
            "training_curves": curves_fig_path.relative_to(PROJECT_ROOT).as_posix(),
            "training_summary": summary_json_path.relative_to(PROJECT_ROOT).as_posix(),
        },
        "test_split_touched": False,
    }
    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\n=== TRAINING COMPLETE ===", flush=True)
    print(f"Epochs completed: {epochs_completed}/{epochs} | Duration: {_format_duration(total_duration)} ({total_duration:.1f}s)", flush=True)
    print(
        f"Best val_loss: {best_val_loss_row['val_loss']:.4f} "
        f"(val_acc={best_val_loss_row['val_accuracy']:.4f}) at epoch {int(best_val_loss_row['epoch'])}",
        flush=True,
    )
    print(
        f"Best val_accuracy: {best_val_acc_row['val_accuracy']:.4f} "
        f"(val_loss={best_val_acc_row['val_loss']:.4f}) at epoch {int(best_val_acc_row['epoch'])}",
        flush=True,
    )
    print(f"Best checkpoint saved to: {best_ckpt_path}", flush=True)
    print(f"Final model saved to: {final_model_path}", flush=True)
    print(f"Training history saved to: {history_csv_path}", flush=True)
    print(f"Training curves saved to: {curves_fig_path}", flush=True)
    print(f"Training summary saved to: {summary_json_path}", flush=True)


if __name__ == "__main__":
    main()
