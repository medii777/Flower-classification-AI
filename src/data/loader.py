"""Deterministic image loading, memory-efficient sequences, and tf.data builders."""

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.utils.config_loader import PROJECT_ROOT


def load_split_dataframe(manifest_path: Path, split: Optional[str] = None) -> pd.DataFrame:
    """Load the dataset split manifest, optionally filtering to one split."""
    df = pd.read_csv(manifest_path)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    return df


def load_image_rgb_uint8(image_path: Path, image_size: Tuple[int, int]) -> np.ndarray:
    """Load an image as RGB uint8 resized to (height, width)."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Failed to read image with OpenCV: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    target_w, target_h = image_size[1], image_size[0]
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return rgb


def preprocess_rgb_uint8(rgb_uint8: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """Resize RGB uint8 image with INTER_AREA and scale to float32 in [0.0, 1.0]."""
    target_w, target_h = image_size[1], image_size[0]
    if rgb_uint8.shape[0] != target_h or rgb_uint8.shape[1] != target_w:
        rgb_uint8 = cv2.resize(rgb_uint8, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return rgb_uint8.astype(np.float32) / 255.0


def decode_and_preprocess_image_bytes(
    image_bytes: bytes,
    image_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode uploaded image bytes identically to training and return (rgb_uint8_orig, model_input_float32).

    Uses OpenCV BGR->RGB decoding first (matching cv2.imread during training) and falls back
    to Pillow RGB conversion for formats like WebP/RGBA/16-bit PNGs before applying the exact
    INTER_AREA resize and /255.0 float32 scaling.
    """
    if not image_bytes:
        raise ValueError("Uploaded file is empty.")

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None:
        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        import io
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(io.BytesIO(image_bytes)) as pil_img:
                rgb_orig = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Unsupported or unreadable image file: {exc}") from exc

    if rgb_orig.ndim != 3 or rgb_orig.shape[0] <= 0 or rgb_orig.shape[1] <= 0 or rgb_orig.shape[2] != 3:
        raise ValueError("Decoded image does not have valid 3-channel RGB dimensions.")

    model_input = preprocess_rgb_uint8(rgb_orig, image_size=image_size)
    return rgb_orig, model_input


def load_image_rgb_float32(image_path: Path, image_size: Tuple[int, int]) -> np.ndarray:
    """Load an image as RGB float32 resized to (height, width) in [0.0, 1.0]."""
    return load_image_rgb_uint8(image_path, image_size).astype(np.float32) / 255.0


def load_split_uint8_arrays(
    manifest_path: Path,
    split: str,
    image_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load split images as compact uint8 arrays and integer labels in manifest order."""
    df = load_split_dataframe(manifest_path, split=split)
    images = np.empty((len(df), image_size[0], image_size[1], 3), dtype=np.uint8)
    for idx, rel_path in enumerate(df["relative_path"]):
        images[idx] = load_image_rgb_uint8(PROJECT_ROOT / rel_path, image_size)
    labels = df["class_id"].to_numpy(dtype=np.int32)
    return images, labels, df


def load_split_arrays(
    manifest_path: Path,
    split: str,
    image_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load all images and integer labels for a split in exact manifest order."""
    df = load_split_dataframe(manifest_path, split=split)
    images = np.empty((len(df), image_size[0], image_size[1], 3), dtype=np.float32)
    for idx, rel_path in enumerate(df["relative_path"]):
        images[idx] = load_image_rgb_float32(PROJECT_ROOT / rel_path, image_size)
    labels = df["class_id"].to_numpy(dtype=np.int32)
    return images, labels, df


def _apply_light_geometric_augmentation(
    img_uint8: np.ndarray,
    rng: np.random.Generator,
    horizontal_flip: bool = True,
    rotation_factor: float = 0.08,
    zoom_factor: float = 0.10,
    color_invariance: bool = False,
    grayscale_prob: float = 0.0,
    hue_shift_prob: float = 0.50,
    hue_max_delta: int = 15,
    sat_range: Tuple[float, float] = (0.70, 1.30),
    val_range: Tuple[float, float] = (0.85, 1.15),
    patch_erase_prob: float = 0.0,
    patch_erase_scale: Tuple[float, float] = (0.12, 0.18),
) -> np.ndarray:
    """Apply deterministic training-only geometric and optional balanced RGB color/structure transforms."""
    out = img_uint8
    if horizontal_flip and rng.random() < 0.5:
        out = cv2.flip(out, 1)

    h, w = out.shape[:2]
    angle_deg = float(rng.uniform(-rotation_factor * 360.0, rotation_factor * 360.0)) if rotation_factor > 0 else 0.0
    scale = float(rng.uniform(1.0 - zoom_factor, 1.0 + zoom_factor)) if zoom_factor > 0 else 1.0
    if angle_deg != 0.0 or scale != 1.0:
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
        out = cv2.warpAffine(
            out,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    if color_invariance:
        if grayscale_prob > 0.0 and rng.random() < grayscale_prob:
            gray = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
            out = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        elif rng.random() < hue_shift_prob:
            hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.int16)
            hue_delta = int(rng.integers(-hue_max_delta, hue_max_delta + 1)) if hue_max_delta > 0 else 0
            sat_scale = float(rng.uniform(sat_range[0], sat_range[1]))
            val_scale = float(rng.uniform(val_range[0], val_range[1]))
            hsv[:, :, 0] = (hsv[:, :, 0] + hue_delta) % 180
            hsv[:, :, 1] = np.clip(np.round(hsv[:, :, 1] * sat_scale), 0, 255)
            hsv[:, :, 2] = np.clip(np.round(hsv[:, :, 2] * val_scale), 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        else:
            alpha = float(rng.uniform(0.85, 1.15))
            beta = float(rng.uniform(-15.0, 15.0))
            out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if patch_erase_prob > 0.0 and rng.random() < patch_erase_prob:
        # Light local occlusion filled with per-channel image mean encourages distributed structural cues
        out = out.copy()
        eh = max(1, int(round(h * float(rng.uniform(patch_erase_scale[0], patch_erase_scale[1])))))
        ew = max(1, int(round(w * float(rng.uniform(patch_erase_scale[0], patch_erase_scale[1])))))
        y0 = int(rng.integers(0, max(1, h - eh + 1)))
        x0 = int(rng.integers(0, max(1, w - ew + 1)))
        mean_rgb = np.round(out.mean(axis=(0, 1))).astype(np.uint8)
        out[y0 : y0 + eh, x0 : x0 + ew] = mean_rgb

    return out


def create_batch_sequence(
    images_uint8: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    augmentation_cfg: Optional[Dict[str, Any]] = None,
    seed: int = 42,
):
    """Create a memory-efficient Keras PyDataset yielding normalized float32 batches."""
    import keras

    class FlowerBatchSequence(keras.utils.PyDataset):
        def __init__(self) -> None:
            super().__init__()
            self.images = images_uint8
            self.labels = labels
            self.batch_size = int(batch_size)
            self.shuffle = bool(shuffle)
            self.seed = int(seed)
            self.epoch = 0
            self.indices = np.arange(len(self.images), dtype=np.int32)
            self.aug_enabled = bool(augmentation_cfg and augmentation_cfg.get("enabled", False))
            self.horizontal_flip = bool(augmentation_cfg.get("horizontal_flip", True)) if augmentation_cfg else False
            self.rotation_factor = float(augmentation_cfg.get("rotation_factor", 0.0)) if augmentation_cfg else 0.0
            self.zoom_factor = float(augmentation_cfg.get("zoom_factor", 0.0)) if augmentation_cfg else 0.0
            self.color_invariance = bool(augmentation_cfg.get("color_invariance", False)) if augmentation_cfg else False
            self.grayscale_prob = float(augmentation_cfg.get("grayscale_prob", 0.0)) if augmentation_cfg else 0.0
            self.hue_shift_prob = float(augmentation_cfg.get("hue_shift_prob", 0.50)) if augmentation_cfg else 0.50
            self.hue_max_delta = int(augmentation_cfg.get("hue_max_delta", 15)) if augmentation_cfg else 15
            self.sat_range = tuple(float(v) for v in augmentation_cfg.get("sat_range", (0.70, 1.30))) if augmentation_cfg else (0.70, 1.30)
            self.val_range = tuple(float(v) for v in augmentation_cfg.get("val_range", (0.85, 1.15))) if augmentation_cfg else (0.85, 1.15)
            self.patch_erase_prob = float(augmentation_cfg.get("patch_erase_prob", 0.0)) if augmentation_cfg else 0.0
            self.patch_erase_scale = tuple(float(v) for v in augmentation_cfg.get("patch_erase_scale", (0.12, 0.18))) if augmentation_cfg else (0.12, 0.18)
            if self.shuffle:
                self._shuffle_indices()

        def _shuffle_indices(self) -> None:
            rng = np.random.default_rng(self.seed + self.epoch)
            self.indices = rng.permutation(len(self.images)).astype(np.int32)

        def __len__(self) -> int:
            return math.ceil(len(self.images) / self.batch_size)

        def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
            start = idx * self.batch_size
            end = min(start + self.batch_size, len(self.images))
            batch_idx = self.indices[start:end]
            batch_imgs = self.images[batch_idx]
            batch_labels = self.labels[batch_idx]

            if self.aug_enabled:
                rng = np.random.default_rng(self.seed * 100000 + self.epoch * 10000 + idx)
                aug_batch = np.empty_like(batch_imgs)
                for i in range(len(batch_imgs)):
                    aug_batch[i] = _apply_light_geometric_augmentation(
                        batch_imgs[i],
                        rng=rng,
                        horizontal_flip=self.horizontal_flip,
                        rotation_factor=self.rotation_factor,
                        zoom_factor=self.zoom_factor,
                        color_invariance=self.color_invariance,
                        grayscale_prob=self.grayscale_prob,
                        hue_shift_prob=self.hue_shift_prob,
                        hue_max_delta=self.hue_max_delta,
                        sat_range=(self.sat_range[0], self.sat_range[1]),
                        val_range=(self.val_range[0], self.val_range[1]),
                        patch_erase_prob=self.patch_erase_prob,
                        patch_erase_scale=(self.patch_erase_scale[0], self.patch_erase_scale[1]),
                    )
                batch_imgs = aug_batch

            return batch_imgs.astype(np.float32) / 255.0, batch_labels

        def on_epoch_end(self) -> None:
            self.epoch += 1
            if self.shuffle:
                self._shuffle_indices()

    return FlowerBatchSequence()


def build_tf_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 42,
):
    """Build a deterministic tf.data.Dataset from preloaded float32 arrays."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(images), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
