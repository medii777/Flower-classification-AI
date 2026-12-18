"""Low-pass (spatial Gaussian), high-pass (Gaussian FFT), and band-pass (DoG FFT) filters."""

from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import cv2
import numpy as np

from src.data.loader import load_image_rgb_float32, load_split_dataframe
from src.utils.config_loader import PROJECT_ROOT, load_config, resolve_path

FILTER_METADATA: Dict[str, Dict[str, str]] = {
    "original": {
        "label": "Original (Unfiltered)",
        "short_name": "Original",
        "description": "Unfiltered 160 × 160 RGB image normalized to [0, 1] — preserves full color and spatial detail.",
    },
    "low_pass": {
        "label": "Low-Pass (Gaussian Spatial)",
        "short_name": "Low-Pass",
        "description": "Gaussian spatial smoothing (σ = 2.5); retains coarse color regions and suppresses fine petal edges.",
    },
    "high_pass": {
        "label": "High-Pass (Gaussian FFT)",
        "short_name": "High-Pass",
        "description": "2D FFT Gaussian high-pass filter (D0 = 15.0 cycles/image); isolates sharp edges, veins, and fine textures.",
    },
    "band_pass": {
        "label": "Band-Pass (DoG FFT)",
        "short_name": "Band-Pass",
        "description": "Peak-normalized Difference-of-Gaussians FFT filter (D_low = 6.0, D_high = 30.0, peak ≈ 15.54 cycles/image); emphasizes mid-band petal contours.",
    },
}


@lru_cache(maxsize=8)
def _radial_frequency_grid(height: int, width: int) -> np.ndarray:
    """Return centered radial frequency matrix D(u, v) in cycles per image."""
    u = np.fft.fftshift(np.fft.fftfreq(width)) * float(width)
    v = np.fft.fftshift(np.fft.fftfreq(height)) * float(height)
    uu, vv = np.meshgrid(u, v)
    return np.sqrt(uu ** 2 + vv ** 2).astype(np.float32)


def high_pass_gaussian_transfer(height: int, width: int, cutoff_d0: float) -> np.ndarray:
    """Compute Gaussian high-pass transfer H_HP(D) = 1 - exp(-D^2 / (2 * D0^2))."""
    d = _radial_frequency_grid(height, width)
    d0 = float(cutoff_d0)
    if d0 <= 0.0:
        raise ValueError(f"cutoff_d0 must be > 0, got {cutoff_d0}")
    return (1.0 - np.exp(-(d ** 2) / (2.0 * (d0 ** 2)))).astype(np.float32)


def band_pass_dog_transfer(
    height: int,
    width: int,
    low_cutoff_d0: float,
    high_cutoff_d0: float,
    normalize_transfer_peak: bool = True,
) -> np.ndarray:
    """Compute DoG band-pass transfer H_BP(D) = exp(-D^2 / D_high^2) - exp(-D^2 / D_low^2)."""
    d_low = float(low_cutoff_d0)
    d_high = float(high_cutoff_d0)
    if d_low <= 0.0 or d_high <= d_low:
        raise ValueError(f"Expected 0 < low_cutoff_d0 < high_cutoff_d0, got {d_low}, {d_high}")
    d = _radial_frequency_grid(height, width)
    h = np.exp(-(d ** 2) / (d_high ** 2)) - np.exp(-(d ** 2) / (d_low ** 2))
    if normalize_transfer_peak:
        peak = float(np.max(h))
        if peak > 0.0:
            h = h / peak
    return h.astype(np.float32)


def _apply_fft_transfer(img_float32: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    """Apply a 2D centered frequency transfer mask independently to each RGB channel."""
    out = np.empty_like(img_float32, dtype=np.float32)
    for ch in range(img_float32.shape[2]):
        f_shift = np.fft.fftshift(np.fft.fft2(img_float32[:, :, ch]))
        filtered_shift = f_shift * transfer
        spatial = np.real(np.fft.ifft2(np.fft.ifftshift(filtered_shift)))
        out[:, :, ch] = spatial.astype(np.float32)
    return out


def _normalize_signed_response(response: np.ndarray, alpha: float) -> np.ndarray:
    """Map signed zero-mean FFT response into [0.0, 1.0] float32 centered at 0.5."""
    scale = float(alpha)
    if scale <= 0.0:
        raise ValueError(f"Calibration scale alpha must be > 0, got {alpha}")
    mapped = 0.5 + np.clip(response / (2.0 * scale), -0.5, 0.5)
    return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def apply_low_pass_spatial(
    img_float32: np.ndarray,
    sigma: float = 2.5,
    kernel_size: int = 0,
) -> np.ndarray:
    """Apply spatial Gaussian low-pass filter to an RGB float32 image in [0, 1]."""
    k = int(kernel_size)
    if k < 0 or (k > 0 and k % 2 == 0):
        raise ValueError(f"kernel_size must be 0 or a positive odd integer, got {kernel_size}")
    blurred = cv2.GaussianBlur(
        img_float32.astype(np.float32),
        (k, k),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )
    return np.clip(blurred, 0.0, 1.0).astype(np.float32)


def apply_high_pass_fft(
    img_float32: np.ndarray,
    cutoff_d0: float = 15.0,
    alpha: float | None = None,
) -> np.ndarray:
    """Apply Gaussian frequency-domain high-pass filter and scale to [0, 1] float32."""
    if alpha is None:
        raise ValueError("High-pass alpha is not calibrated. Run train-split calibration first.")
    h, w = img_float32.shape[:2]
    transfer = high_pass_gaussian_transfer(h, w, cutoff_d0=cutoff_d0)
    raw_resp = _apply_fft_transfer(img_float32, transfer)
    return _normalize_signed_response(raw_resp, alpha=alpha)


def apply_band_pass_fft(
    img_float32: np.ndarray,
    low_cutoff_d0: float = 6.0,
    high_cutoff_d0: float = 30.0,
    normalize_transfer_peak: bool = True,
    alpha: float | None = None,
) -> np.ndarray:
    """Apply DoG frequency-domain band-pass filter and scale to [0, 1] float32."""
    if alpha is None:
        raise ValueError("Band-pass alpha is not calibrated. Run train-split calibration first.")
    h, w = img_float32.shape[:2]
    transfer = band_pass_dog_transfer(
        h,
        w,
        low_cutoff_d0=low_cutoff_d0,
        high_cutoff_d0=high_cutoff_d0,
        normalize_transfer_peak=normalize_transfer_peak,
    )
    raw_resp = _apply_fft_transfer(img_float32, transfer)
    return _normalize_signed_response(raw_resp, alpha=alpha)


def to_display_uint8(img_float32: np.ndarray) -> np.ndarray:
    """Convert a [0.0, 1.0] float32 RGB tensor to uint8 for visual rendering and download."""
    return np.clip(np.round(img_float32 * 255.0), 0, 255).astype(np.uint8)


def apply_filter(
    img_float32: np.ndarray,
    condition: str,
    filters_cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply one of ('original', 'low_pass', 'high_pass', 'band_pass').

    Returns (model_input_float32, display_uint8), both shape (H, W, 3).
    """
    if img_float32.ndim != 3 or img_float32.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB float32 image, got {img_float32.shape}")

    if condition == "original":
        processed = np.clip(img_float32, 0.0, 1.0).astype(np.float32)
    elif condition == "low_pass":
        lp_cfg = filters_cfg["low_pass"]
        processed = apply_low_pass_spatial(
            img_float32,
            sigma=float(lp_cfg["sigma"]),
            kernel_size=int(lp_cfg.get("kernel_size", 0)),
        )
    elif condition == "high_pass":
        hp_cfg = filters_cfg["high_pass"]
        processed = apply_high_pass_fft(
            img_float32,
            cutoff_d0=float(hp_cfg["cutoff_d0"]),
            alpha=hp_cfg.get("alpha"),
        )
    elif condition == "band_pass":
        bp_cfg = filters_cfg["band_pass"]
        processed = apply_band_pass_fft(
            img_float32,
            low_cutoff_d0=float(bp_cfg["low_cutoff_d0"]),
            high_cutoff_d0=float(bp_cfg["high_cutoff_d0"]),
            normalize_transfer_peak=bool(bp_cfg.get("normalize_transfer_peak", True)),
            alpha=bp_cfg.get("alpha"),
        )
    else:
        raise ValueError(f"Unknown filter condition: {condition}")

    return processed, to_display_uint8(processed)


def calibrate_filter_alphas(
    manifest_path: Path,
    image_size: Tuple[int, int],
    filters_cfg: Dict[str, Any],
    output_json: Path,
) -> Dict[str, Any]:
    """Calibrate high-pass and band-pass alpha strictly on the train split."""
    train_df = load_split_dataframe(manifest_path, split="train")
    if train_df.empty:
        raise ValueError("Train split is empty; cannot calibrate filter alpha values.")
    assert set(train_df["split"].unique()) == {"train"}

    h, w = int(image_size[0]), int(image_size[1])
    hp_cfg = filters_cfg["high_pass"]
    bp_cfg = filters_cfg["band_pass"]
    hp_pct = float(hp_cfg.get("calibration_percentile", 99.5))
    bp_pct = float(bp_cfg.get("calibration_percentile", 99.5))

    hp_transfer = high_pass_gaussian_transfer(h, w, cutoff_d0=float(hp_cfg["cutoff_d0"]))
    bp_transfer = band_pass_dog_transfer(
        h,
        w,
        low_cutoff_d0=float(bp_cfg["low_cutoff_d0"]),
        high_cutoff_d0=float(bp_cfg["high_cutoff_d0"]),
        normalize_transfer_peak=bool(bp_cfg.get("normalize_transfer_peak", True)),
    )

    hp_per_image_pcts = []
    bp_per_image_pcts = []

    for rel_path in train_df["relative_path"]:
        img = load_image_rgb_float32(PROJECT_ROOT / rel_path, (h, w))
        hp_abs = np.abs(_apply_fft_transfer(img, hp_transfer))
        bp_abs = np.abs(_apply_fft_transfer(img, bp_transfer))
        hp_per_image_pcts.append(float(np.percentile(hp_abs, hp_pct)))
        bp_per_image_pcts.append(float(np.percentile(bp_abs, bp_pct)))

    hp_alpha = float(np.median(hp_per_image_pcts))
    bp_alpha = float(np.median(bp_per_image_pcts))

    calibration = {
        "calibration_split": "train",
        "train_images_used": int(len(train_df)),
        "val_or_test_touched": False,
        "image_size": [h, w],
        "normalization_formula": "0.5 + clip(response / (2 * alpha), -0.5, 0.5)",
        "high_pass": {
            "type": hp_cfg["type"],
            "cutoff_d0": float(hp_cfg["cutoff_d0"]),
            "calibration_percentile": hp_pct,
            "aggregation": "median_across_train_images",
            "alpha": round(hp_alpha, 8),
        },
        "band_pass": {
            "type": bp_cfg["type"],
            "low_cutoff_d0": float(bp_cfg["low_cutoff_d0"]),
            "high_cutoff_d0": float(bp_cfg["high_cutoff_d0"]),
            "normalize_transfer_peak": bool(bp_cfg.get("normalize_transfer_peak", True)),
            "calibration_percentile": bp_pct,
            "aggregation": "median_across_train_images",
            "alpha": round(bp_alpha, 8),
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return calibration


def load_calibrated_filters_config(
    cfg: Dict[str, Any] | None = None,
    calibration_path: Path | None = None,
) -> Dict[str, Any]:
    """Return filters config populated with train-calibrated alpha values."""
    cfg = cfg or load_config()
    filters_cfg = json.loads(json.dumps(cfg["filters"]))
    cal_path = calibration_path or resolve_path("results/filter_calibration.json")
    if cal_path.is_file():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        if filters_cfg["high_pass"].get("alpha") is None:
            filters_cfg["high_pass"]["alpha"] = cal_data["high_pass"]["alpha"]
        if filters_cfg["band_pass"].get("alpha") is None:
            filters_cfg["band_pass"]["alpha"] = cal_data["band_pass"]["alpha"]
    return filters_cfg
