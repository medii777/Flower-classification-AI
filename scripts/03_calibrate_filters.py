"""Calibrate high-pass and band-pass normalization alphas strictly on the train split."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.filters.frequency_filters import calibrate_filter_alphas
from src.utils.config_loader import load_config, resolve_path


def main() -> None:
    cfg = load_config()
    ds_cfg = cfg["dataset"]
    image_size = (int(ds_cfg["image_size"][0]), int(ds_cfg["image_size"][1]))
    manifest_path = resolve_path(cfg["paths"]["splits_manifest"])
    cal_json_path = resolve_path("results/filter_calibration.json")

    calibration = calibrate_filter_alphas(
        manifest_path=manifest_path,
        image_size=image_size,
        filters_cfg=cfg["filters"],
        output_json=cal_json_path,
    )

    # Persist calibrated alpha values back into config/config.yaml for reproducibility
    cfg_path = resolve_path("config/config.yaml")
    raw_yaml = cfg_path.read_text(encoding="utf-8")
    loaded = yaml.safe_load(raw_yaml)
    loaded["filters"]["high_pass"]["alpha"] = calibration["high_pass"]["alpha"]
    loaded["filters"]["band_pass"]["alpha"] = calibration["band_pass"]["alpha"]

    # Update only the two alpha lines cleanly without stripping comments
    hp_alpha = calibration["high_pass"]["alpha"]
    bp_alpha = calibration["band_pass"]["alpha"]
    lines = []
    section = None
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if stripped.startswith("high_pass:"):
            section = "high_pass"
        elif stripped.startswith("band_pass:"):
            section = "band_pass"
        elif stripped.startswith("evaluation:"):
            section = None

        if section == "high_pass" and stripped.startswith("alpha:"):
            line = f"    alpha: {hp_alpha}  # Calibrated strictly on train split (99.5th pct median)"
        elif section == "band_pass" and stripped.startswith("alpha:"):
            line = f"    alpha: {bp_alpha}  # Calibrated strictly on train split (99.5th pct median)"
        lines.append(line)

    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== FILTER CALIBRATION COMPLETE (TRAIN SPLIT ONLY) ===")
    print(json.dumps(calibration, indent=2))
    print(f"Saved calibration JSON to: {cal_json_path}")
    print(f"Updated calibrated alpha values in: {cfg_path}")


if __name__ == "__main__":
    main()
