"""Phase 2 script: download, verify, and deterministically split TF Flowers."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download import download_and_extract_flowers
from src.data.split import create_stratified_splits
from src.data.verify import verify_dataset
from src.utils.config_loader import load_config, resolve_path
from src.utils.reproducibility import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare TF Flowers dataset splits.")
    parser.add_argument("--force-download", action="store_true", help="Re-download and re-extract archive.")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_global_seed(seed, configure_tensorflow=False)

    ds_cfg = cfg["dataset"]
    extracted_dir = download_and_extract_flowers(
        download_url=ds_cfg["download_url"],
        raw_data_dir=resolve_path(cfg["paths"]["raw_data_dir"]),
        extracted_dir=resolve_path(cfg["paths"]["extracted_dir"]),
        archive_name=ds_cfg["archive_name"],
        expected_classes=ds_cfg["classes"],
        force_download=args.force_download,
    )

    records, report = verify_dataset(
        extracted_dir=extracted_dir,
        classes=ds_cfg["classes"],
        report_path=resolve_path(cfg["paths"]["verification_report"]),
        overview_fig_path=resolve_path(cfg["paths"]["figures_dir"]) / "dataset_overview.png",
        deduplicate=bool(ds_cfg.get("deduplicate", True)),
        exclude_cross_class_duplicates=bool(ds_cfg.get("exclude_cross_class_duplicates", True)),
    )

    print("\n=== DATASET VERIFICATION & DEDUPLICATION SUMMARY ===")
    print(f"Raw valid images: {report['raw_total_valid_images']}")
    print(f"Cleaned valid images: {report['total_valid_images']}")
    print(f"Corrupted images: {report['total_corrupted_images']}")
    print(f"Raw class distribution: {report['raw_class_distribution']}")
    print(f"Cleaned class distribution: {report['class_distribution']}")
    print(
        f"Exact duplicate groups detected: {report['exact_duplicate_groups_count']} "
        f"(extra files: {report['exact_duplicate_extra_files']}, "
        f"cross-class: {report['cross_class_duplicates_count']})"
    )
    dedup = report["deduplication"]
    print(
        f"Deduplication applied ({dedup['enabled']}): excluded {dedup['total_excluded_files']} files "
        f"(same-class removed: {dedup['same_class_files_removed']}, "
        f"cross-class excluded: {dedup['cross_class_files_excluded']})"
    )
    print(
        f"Remaining duplicate SHA-256 hashes: {report['remaining_duplicate_hashes_count']} "
        f"(unique hashes: {report['unique_sha256_count']})"
    )
    print(f"Dimension stats: {report['dimension_stats']}")

    splits_cfg = ds_cfg["splits"]
    df_splits = create_stratified_splits(
        records=records,
        train_ratio=float(splits_cfg["train_ratio"]),
        val_ratio=float(splits_cfg["val_ratio"]),
        test_ratio=float(splits_cfg["test_ratio"]),
        seed=seed,
        output_csv=resolve_path(cfg["paths"]["splits_manifest"]),
    )

    print("\n=== STRATIFIED SPLIT SUMMARY ===")
    print(df_splits.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("\nTotal per split:")
    print(df_splits["split"].value_counts())
    print(f"\nSaved split manifest to {resolve_path(cfg['paths']['splits_manifest'])}")


if __name__ == "__main__":
    main()
