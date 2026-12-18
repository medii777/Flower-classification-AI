"""Dataset inspection, readability check, duplicate detection, and summary visualization."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.utils.config_loader import PROJECT_ROOT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def deduplicate_records(
    records: List[Dict[str, Any]],
    exclude_cross_class: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministically deduplicate records by SHA-256 hash.

    For same-class duplicate groups, keeps the first lexicographically sorted
    relative_path and excludes extra copies. For cross-class duplicate groups,
    excludes all copies when exclude_cross_class is True.
    """
    hash_to_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r["relative_path"]):
        hash_to_records[rec["sha256"]].append(rec)

    cleaned_records: List[Dict[str, Any]] = []
    excluded_files: List[Dict[str, str]] = []
    same_class_groups = 0
    same_class_removed = 0
    cross_class_groups = 0
    cross_class_removed = 0

    for sha, recs in sorted(hash_to_records.items(), key=lambda item: item[1][0]["relative_path"]):
        if len(recs) == 1:
            cleaned_records.append(recs[0])
            continue

        distinct_labels = sorted({r["label"] for r in recs})
        if len(distinct_labels) > 1:
            cross_class_groups += 1
            if exclude_cross_class:
                for rec in recs:
                    cross_class_removed += 1
                    excluded_files.append(
                        {
                            "sha256": sha,
                            "relative_path": rec["relative_path"],
                            "label": rec["label"],
                            "reason": f"cross_class_duplicate ({', '.join(distinct_labels)})",
                        }
                    )
            else:
                cleaned_records.append(recs[0])
                for rec in recs[1:]:
                    cross_class_removed += 1
                    excluded_files.append(
                        {
                            "sha256": sha,
                            "relative_path": rec["relative_path"],
                            "label": rec["label"],
                            "reason": "cross_class_duplicate_extra_copy",
                        }
                    )
        else:
            same_class_groups += 1
            cleaned_records.append(recs[0])
            for rec in recs[1:]:
                same_class_removed += 1
                excluded_files.append(
                    {
                        "sha256": sha,
                        "relative_path": rec["relative_path"],
                        "label": rec["label"],
                        "reason": f"same_class_duplicate (retained {recs[0]['relative_path']})",
                    }
                )

    cleaned_records.sort(key=lambda r: r["relative_path"])
    summary = {
        "enabled": True,
        "exclude_cross_class_duplicates": exclude_cross_class,
        "same_class_groups_deduplicated": same_class_groups,
        "same_class_files_removed": same_class_removed,
        "cross_class_groups_excluded": cross_class_groups,
        "cross_class_files_excluded": cross_class_removed,
        "total_excluded_files": len(excluded_files),
        "excluded_files": excluded_files,
    }
    return cleaned_records, summary


def verify_dataset(
    extracted_dir: Path,
    classes: List[str],
    report_path: Path,
    overview_fig_path: Path,
    deduplicate: bool = True,
    exclude_cross_class_duplicates: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Inspect all images across classes, detect corruption/duplicates, clean, and save report."""
    raw_records: List[Dict[str, Any]] = []
    corrupted_files: List[Dict[str, str]] = []
    non_image_files: List[str] = []
    raw_class_counts: Counter = Counter()
    hash_to_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for class_id, class_name in enumerate(sorted(classes)):
        class_dir = extracted_dir / class_name
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                non_image_files.append(str(file_path.relative_to(PROJECT_ROOT)))
                continue

            rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img_rgb:
                    rgb = img_rgb.convert("RGB")
                    width, height = rgb.size
                    mode = img_rgb.mode
                if width <= 0 or height <= 0:
                    raise ValueError(f"Invalid dimensions: {width}x{height}")
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted_files.append({"relative_path": rel_path, "error": str(exc)})
                continue

            sha256 = _sha256_file(file_path)
            record = {
                "relative_path": rel_path,
                "label": class_name,
                "class_id": class_id,
                "width": int(width),
                "height": int(height),
                "original_mode": mode,
                "sha256": sha256,
            }
            raw_records.append(record)
            raw_class_counts[class_name] += 1
            hash_to_records[sha256].append(record)

    exact_duplicate_groups = [
        {
            "sha256": sha,
            "count": len(recs),
            "files": [{"relative_path": r["relative_path"], "label": r["label"]} for r in recs],
        }
        for sha, recs in hash_to_records.items()
        if len(recs) > 1
    ]
    cross_class_duplicates = [
        grp for grp in exact_duplicate_groups if len({f["label"] for f in grp["files"]}) > 1
    ]

    if deduplicate:
        cleaned_records, dedup_summary = deduplicate_records(
            raw_records, exclude_cross_class=exclude_cross_class_duplicates
        )
    else:
        cleaned_records = sorted(raw_records, key=lambda r: r["relative_path"])
        dedup_summary = {
            "enabled": False,
            "exclude_cross_class_duplicates": exclude_cross_class_duplicates,
            "same_class_groups_deduplicated": 0,
            "same_class_files_removed": 0,
            "cross_class_groups_excluded": 0,
            "cross_class_files_excluded": 0,
            "total_excluded_files": 0,
            "excluded_files": [],
        }

    cleaned_class_counts: Counter = Counter(r["label"] for r in cleaned_records)
    widths = [r["width"] for r in cleaned_records]
    heights = [r["height"] for r in cleaned_records]
    unique_hashes = {r["sha256"] for r in cleaned_records}
    remaining_dups = len(cleaned_records) - len(unique_hashes)
    if deduplicate and remaining_dups != 0:
        raise RuntimeError(f"Deduplication failed: {remaining_dups} duplicate SHA-256 hashes remain.")

    report: Dict[str, Any] = {
        "raw_total_valid_images": len(raw_records),
        "total_valid_images": len(cleaned_records),
        "total_corrupted_images": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "non_image_files_ignored": non_image_files,
        "raw_class_distribution": {cls: int(raw_class_counts[cls]) for cls in sorted(classes)},
        "class_distribution": {cls: int(cleaned_class_counts[cls]) for cls in sorted(classes)},
        "unique_sha256_count": len(unique_hashes),
        "remaining_duplicate_hashes_count": remaining_dups,
        "exact_duplicate_groups_count": len(exact_duplicate_groups),
        "exact_duplicate_extra_files": sum(g["count"] - 1 for g in exact_duplicate_groups),
        "cross_class_duplicates_count": len(cross_class_duplicates),
        "exact_duplicate_groups": exact_duplicate_groups,
        "deduplication": dedup_summary,
        "dimension_stats": {
            "width_min": int(min(widths)) if widths else 0,
            "width_max": int(max(widths)) if widths else 0,
            "width_median": float(np.median(widths)) if widths else 0.0,
            "height_min": int(min(heights)) if heights else 0,
            "height_max": int(max(heights)) if heights else 0,
            "height_median": float(np.median(heights)) if heights else 0.0,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    _save_dataset_overview_figure(cleaned_records, sorted(classes), cleaned_class_counts, overview_fig_path)
    return cleaned_records, report


def _save_dataset_overview_figure(
    records: List[Dict[str, Any]],
    classes: List[str],
    class_counts: Counter,
    output_path: Path,
) -> None:
    """Save class distribution bar chart and 2 sample images per class."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    grid = fig.add_gridspec(3, len(classes), height_ratios=[1.1, 1.0, 1.0])

    ax_bar = fig.add_subplot(grid[0, :])
    counts = [class_counts[c] for c in classes]
    bars = ax_bar.bar(classes, counts, color=["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B"])
    ax_bar.set_title("TF Flowers Class Distribution (Verified Valid Images)", fontsize=13, fontweight="bold")
    ax_bar.set_ylabel("Image Count")
    ax_bar.grid(axis="y", alpha=0.3)
    for bar, count in zip(bars, counts):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 10,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    by_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_class[rec["label"]].append(rec)

    for col_idx, cls in enumerate(classes):
        samples = by_class[cls][:2]
        for row_offset, rec in enumerate(samples):
            ax = fig.add_subplot(grid[row_offset + 1, col_idx])
            with Image.open(PROJECT_ROOT / rec["relative_path"]) as img:
                ax.imshow(img.convert("RGB"))
            ax.set_title(f"{cls}\n({rec['width']}x{rec['height']})", fontsize=9)
            ax.axis("off")

    fig.savefig(output_path, dpi=150)
    plt.close(fig)
