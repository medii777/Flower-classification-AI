"""Streamlit frontend for the Flower Classification CNN & Frequency Filtering Research Demo."""

import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import keras
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.data.loader import decode_and_preprocess_image_bytes
from src.filters.frequency_filters import (
    FILTER_METADATA,
    apply_filter,
    load_calibrated_filters_config,
)
from src.utils.config_loader import load_config, resolve_path

CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "daisy": "Daisy",
    "dandelion": "Dandelion",
    "roses": "Roses",
    "sunflowers": "Sunflowers",
    "tulips": "Tulips",
}

CLASS_DESCRIPTIONS: Dict[str, str] = {
    "daisy": "White ray florets surrounding a bright yellow central disc",
    "dandelion": "Dense golden-yellow composite flower heads or white seed puffs",
    "roses": "Layered spiral petals across red, pink, white, or yellow varieties",
    "sunflowers": "Large radiant yellow petals framing a dark brown seed head",
    "tulips": "Cup-shaped symmetrical blossoms on upright stems",
}

FILTER_CONDITIONS: List[str] = ["original", "low_pass", "high_pass", "band_pass"]
MODEL_OPTION_BASELINE = "Original baseline CNN (Epoch 33)"
MODEL_OPTION_STRUCTURE = "Balanced RGB Color + Structure CNN"


@st.cache_data(show_spinner=False)
def load_app_metadata() -> Dict[str, Any]:
    """Load config, train-calibrated filter parameters, and model summaries."""
    cfg = load_config()
    filters_cfg = load_calibrated_filters_config(cfg)

    baseline_summary_path = resolve_path(cfg["paths"]["training_summary"])
    baseline_summary: Dict[str, Any] = {}
    if baseline_summary_path.is_file():
        baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))

    cal_path = resolve_path("results/filter_calibration.json")
    calibration: Dict[str, Any] = {}
    if cal_path.is_file():
        calibration = json.loads(cal_path.read_text(encoding="utf-8"))

    return {
        "cfg": cfg,
        "filters_cfg": filters_cfg,
        "calibration": calibration,
        "baseline_summary": baseline_summary,
        "baseline_checkpoint": str(resolve_path(cfg["paths"]["model_checkpoint"])),
        "structure_checkpoint": str(resolve_path("models/best_flower_cnn_structure.keras")),
        "structure_summary_path": str(resolve_path("results/training_summary_structure.json")),
    }


def get_structure_model_status(meta: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Return whether the balanced RGB Color + Structure model checkpoint is ready."""
    summary_path = Path(meta["structure_summary_path"])
    ckpt_path = Path(meta["structure_checkpoint"])
    hist_path = resolve_path("results/training_history_structure.csv")
    if not ckpt_path.is_file():
        return False, {}
    if summary_path.is_file():
        try:
            return True, json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return False, {}
    if hist_path.is_file():
        try:
            hist_df = pd.read_csv(hist_path)
            if not hist_df.empty:
                best_row = hist_df.iloc[int(hist_df["val_loss"].idxmin())]
                return True, {
                    "parameters": meta["baseline_summary"].get("parameters", {"trainable_params": 616421}),
                    "results": {
                        "best_val_loss_epoch": int(best_row["epoch"]) + 1,
                        "epochs_completed": int(len(hist_df)),
                        "best_val_loss": float(best_row["val_loss"]),
                        "val_accuracy_at_best_val_loss": float(best_row["val_accuracy"]),
                    },
                }
        except Exception:
            return False, {}
    return False, {}


@st.cache_resource(show_spinner="Loading trained CNN checkpoint...")
def load_trained_cnn(checkpoint_path: str) -> keras.Model:
    """Load a frozen trained Keras checkpoint once per server session."""
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Model checkpoint not found at: {ckpt}")
    return keras.models.load_model(str(ckpt))


def predict_flower_batch(
    model: keras.Model,
    model_inputs_float32: List[np.ndarray],
    classes: List[str],
) -> List[Tuple[str, float, pd.DataFrame]]:
    """Run forward inference on a batch of (160, 160, 3) float32 tensors in [0, 1]."""
    batch = np.stack(model_inputs_float32, axis=0)
    probs_batch = model.predict(batch, verbose=0).astype(float)
    results: List[Tuple[str, float, pd.DataFrame]] = []

    for probs in probs_batch:
        prob_sum = float(np.sum(probs))
        if not np.isfinite(prob_sum) or prob_sum <= 0.0:
            raise ValueError("Model returned invalid probability values.")
        probs = probs / prob_sum

        best_idx = int(np.argmax(probs))
        predicted_key = classes[best_idx]
        confidence = float(probs[best_idx])

        df = pd.DataFrame(
            {
                "Category": [CLASS_DISPLAY_NAMES.get(c, c.title()) for c in classes],
                "Class": classes,
                "Probability": probs,
                "Confidence (%)": np.round(probs * 100.0, 2),
            }
        ).sort_values("Probability", ascending=False, ignore_index=True)
        results.append((predicted_key, confidence, df))

    return results


def encode_png_bytes(img_uint8: np.ndarray) -> bytes:
    """Encode a uint8 RGB NumPy image to downloadable PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(img_uint8, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def compute_all_filtered_views(
    model_input_orig: np.ndarray,
    filters_cfg: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Compute Original, Low-Pass, High-Pass, and Band-Pass tensors and visual previews."""
    views: Dict[str, Dict[str, Any]] = {}
    for cond in FILTER_CONDITIONS:
        tensor_f32, preview_u8 = apply_filter(model_input_orig, cond, filters_cfg)
        views[cond] = {
            "tensor": tensor_f32,
            "preview": preview_u8,
            "png_bytes": encode_png_bytes(preview_u8),
        }
    return views


def _init_session_state() -> None:
    """Initialize per-session state keys."""
    st.session_state.setdefault("last_file_digest", None)
    st.session_state.setdefault("selected_model_label", MODEL_OPTION_BASELINE)
    st.session_state.setdefault("active_mode", None)  # None | "original" | "all_filters"
    st.session_state.setdefault("condition_predictions", {})
    st.session_state.setdefault("cached_filtered_views", {})
    st.session_state.setdefault("cached_views_digest", None)
    st.session_state.setdefault("prediction_model_label", None)
    st.session_state.setdefault("prediction_error", None)


st.set_page_config(
    page_title="Flower Classification CNN",
    page_icon=":material/local_florist:",
    layout="wide",
)

_init_session_state()

meta = load_app_metadata()
cfg = meta["cfg"]
filters_cfg = meta["filters_cfg"]
calibration = meta["calibration"]
baseline_summary = meta["baseline_summary"]
structure_ready, structure_summary = get_structure_model_status(meta)

ds_cfg = cfg["dataset"]
model_cfg = cfg["model"]
train_cfg = cfg["training"]
classes: List[str] = list(ds_cfg["classes"])
image_size = (int(ds_cfg["image_size"][0]), int(ds_cfg["image_size"][1]))

# --- Sidebar: Model Selection & Pipeline Metadata ---
with st.sidebar:
    st.header("Model selection", icon=":material/neurology:")

    available_models = [MODEL_OPTION_BASELINE]
    if structure_ready:
        available_models.append(MODEL_OPTION_STRUCTURE)
    if st.session_state["selected_model_label"] not in available_models:
        st.session_state["selected_model_label"] = MODEL_OPTION_BASELINE

    selected_model_label = st.radio(
        "Active CNN model",
        options=available_models,
        key="selected_model_label",
        help="Switch between the frozen Epoch 33 baseline CNN and the balanced RGB Color + Structure CNN once verified.",
    )

    if not structure_ready:
        st.caption(
            ":orange-badge[Training in progress] **Balanced RGB Color + Structure CNN** "
            "will appear as a selectable option automatically once its training completes and is verified."
        )

    active_ckpt = (
        meta["structure_checkpoint"]
        if selected_model_label == MODEL_OPTION_STRUCTURE and structure_ready
        else meta["baseline_checkpoint"]
    )
    active_summary = (
        structure_summary
        if selected_model_label == MODEL_OPTION_STRUCTURE and structure_ready
        else baseline_summary
    )

    model: keras.Model | None = None
    model_load_error: str | None = None
    try:
        model = load_trained_cnn(active_ckpt)
    except Exception as exc:
        model_load_error = str(exc)

    if model is not None:
        st.badge("Checkpoint ready", icon=":material/check_circle:", color="green")
    else:
        st.badge("Checkpoint unavailable", icon=":material/error:", color="red")

    params_info = active_summary.get("parameters", {})
    results_info = active_summary.get("results", {})
    train_info = baseline_summary.get("training_config", {})

    st.caption(
        f"**Checkpoint:** `{Path(active_ckpt).as_posix() if Path(active_ckpt).is_relative_to(PROJECT_ROOT) is False else Path(active_ckpt).relative_to(PROJECT_ROOT).as_posix()}`  \n"
        f"**Selected epoch:** {results_info.get('best_val_loss_epoch', 33)} / "
        f"{results_info.get('epochs_completed', 40)} (min val loss)  \n"
        f"**Best val loss / acc:** {results_info.get('best_val_loss', 0.5477):.4f} / "
        f"{results_info.get('val_accuracy_at_best_val_loss', 0.7855) * 100:.2f}%  \n"
        f"**Training mode:** Custom CNN from scratch (`pretrained={model_cfg.get('pretrained', False)}`)  \n"
        f"**Input shape:** {image_size[0]} × {image_size[1]} × {ds_cfg.get('channels', 3)} RGB (`[0, 1]` float32)  \n"
        f"**Trainable params:** {params_info.get('trainable_params', 616421):,}"
    )

    st.subheader("Filter calibration (train only)", icon=":material/tune:")
    hp_alpha = filters_cfg["high_pass"].get("alpha")
    bp_alpha = filters_cfg["band_pass"].get("alpha")
    st.caption(
        f"• **Low-Pass:** Gaussian blur (`σ = {filters_cfg['low_pass']['sigma']}`)  \n"
        f"• **High-Pass:** Gaussian FFT (`D0 = {filters_cfg['high_pass']['cutoff_d0']}`, `α = {hp_alpha:.5f}`)  \n"
        f"• **Band-Pass:** DoG FFT (`D_low = {filters_cfg['band_pass']['low_cutoff_d0']}`, "
        f"`D_high = {filters_cfg['band_pass']['high_cutoff_d0']}`, `α = {bp_alpha:.5f}`)  \n"
        f"Calibrated strictly on `{calibration.get('train_images_used', 2566):,}` `train` images (`val`/`test` untouched)."
    )

    st.subheader("Dataset splits", icon=":material/dataset:")
    st.caption(
        f"Deduplicated TF Flowers (`3,666` images, `SEED={cfg['project']['random_seed']}`):  \n"
        f"- Train: `{train_info.get('train_samples', 2566):,}` images  \n"
        f"- Validation: `{train_info.get('val_samples', 550):,}` images  \n"
        f"- Test: `550` images (held out; untouched)"
    )

# Clear predictions if user switched models
if st.session_state["prediction_model_label"] not in (None, selected_model_label):
    st.session_state["condition_predictions"] = {}
    st.session_state["active_mode"] = None
    st.session_state["prediction_model_label"] = None
    st.session_state["prediction_error"] = None

# --- Header ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Flower Classification CNN", icon=":material/local_florist:")
    st.badge(selected_model_label, icon=":material/verified:", color="green")

st.markdown(
    "Research workbench comparing **Unfiltered Original**, **Low-Pass (Spatial Gaussian)**, "
    "**High-Pass (Gaussian FFT)**, and **Band-Pass (DoG FFT)** image representations on a "
    "compact 4-block Convolutional Neural Network trained from scratch on TensorFlow Flowers."
)

# --- Supported Five Flower Categories ---
with st.container(border=True):
    st.subheader("Five flower categories", icon=":material/category:")
    cat_cols = st.columns(len(classes))
    for col, cls_key in zip(cat_cols, classes):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{CLASS_DISPLAY_NAMES.get(cls_key, cls_key.title())}**")
            st.caption(CLASS_DESCRIPTIONS.get(cls_key, ""))

if model_load_error is not None:
    st.error(
        f"Could not load trained model checkpoint at `{active_ckpt}`: {model_load_error}",
        title="Model loading error",
        icon=":material/error:",
    )

# --- Upload & Action Controls ---
upload_col, control_col = st.columns([1.05, 1.0], gap="medium")

decoded_rgb: np.ndarray | None = None
model_input_orig: np.ndarray | None = None
decode_error: str | None = None
uploaded_name: str | None = None
file_digest: str | None = None

with upload_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Upload flower image", icon=":material/upload_file:")
        uploaded_file = st.file_uploader(
            "Choose a flower image (JPG, JPEG, JFIF, PNG, or WEBP)",
            type=["jpg", "jpeg", "jfif", "png", "webp"],
            accept_multiple_files=False,
            key="flower_uploader",
            help="Upload a flower image to classify the original image or compare all frequency filters.",
        )

        if uploaded_file is not None:
            uploaded_name = uploaded_file.name
            raw_bytes = uploaded_file.getvalue()
            file_digest = hashlib.sha256(raw_bytes).hexdigest()

            if st.session_state["last_file_digest"] != file_digest:
                st.session_state["last_file_digest"] = file_digest
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["cached_filtered_views"] = {}
                st.session_state["cached_views_digest"] = None
                st.session_state["prediction_error"] = None

            try:
                decoded_rgb, model_input_orig = decode_and_preprocess_image_bytes(
                    raw_bytes,
                    image_size=image_size,
                )
            except Exception as exc:
                decode_error = str(exc)
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["cached_filtered_views"] = {}
                st.session_state["cached_views_digest"] = None
                st.session_state["prediction_error"] = decode_error

            if decoded_rgb is not None:
                orig_h, orig_w = decoded_rgb.shape[:2]
                st.image(
                    decoded_rgb,
                    caption=f"Uploaded original: {uploaded_name} ({orig_w} × {orig_h} px)",
                    alt=f"Uploaded flower image preview for {uploaded_name}",
                    width="stretch",
                )
            elif decode_error is not None:
                st.error(
                    f"Unable to decode **{uploaded_name}**. Please upload a valid image file. ({decode_error})",
                    title="Invalid image file",
                    icon=":material/broken_image:",
                )
        else:
            if st.session_state["last_file_digest"] is not None:
                st.session_state["last_file_digest"] = None
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["cached_filtered_views"] = {}
                st.session_state["cached_views_digest"] = None
                st.session_state["prediction_error"] = None
            st.info(
                "Upload a flower image above, then choose **Predict Original** for unfiltered inference "
                "or **Apply All Filters & Predict** to compare all four representations.",
                icon=":material/add_photo_alternate:",
            )

with control_col:
    with st.container(border=True, height="stretch"):
        st.subheader("Inference actions", icon=":material/tune:")
        st.markdown(
            "- **Predict Original:** Runs the selected CNN only on the uploaded unfiltered image.\n"
            "- **Apply All Filters & Predict:** Generates Low-Pass, High-Pass, and Band-Pass images "
            "and runs separate CNN predictions on all four representations."
        )

        with st.container(horizontal=True, vertical_alignment="center"):
            predict_original_clicked = st.button(
                "Predict Original",
                key="predict_original_button",
                type="secondary",
                icon=":material/psychiatry:",
                width="stretch",
                disabled=(model is None),
            )
            apply_all_clicked = st.button(
                "Apply All Filters & Predict",
                key="apply_all_button",
                type="primary",
                icon=":material/auto_awesome_motion:",
                width="stretch",
                disabled=(model is None),
            )

        clear_clicked = st.button(
            "Clear results",
            key="clear_button",
            icon=":material/restart_alt:",
            width="content",
            disabled=(
                st.session_state["active_mode"] is None
                and not st.session_state["condition_predictions"]
                and st.session_state["prediction_error"] is None
            ),
        )

        if clear_clicked:
            st.session_state["active_mode"] = None
            st.session_state["condition_predictions"] = {}
            st.session_state["cached_filtered_views"] = {}
            st.session_state["cached_views_digest"] = None
            st.session_state["prediction_error"] = None
            st.rerun()

        if predict_original_clicked:
            if uploaded_file is None:
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["prediction_error"] = "Please upload a flower image before clicking Predict Original."
            elif decode_error is not None or model_input_orig is None:
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["prediction_error"] = decode_error or "Could not preprocess the uploaded image."
            elif model is None:
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["prediction_error"] = "Trained CNN checkpoint is not loaded."
            else:
                try:
                    with st.spinner("Running CNN inference on original unfiltered 160 × 160 RGB image..."):
                        pred_key, conf, prob_df = predict_flower_batch(
                            model,
                            [model_input_orig],
                            classes,
                        )[0]
                    st.session_state["active_mode"] = "original"
                    st.session_state["condition_predictions"] = {
                        "original": {
                            "condition": "original",
                            "condition_label": FILTER_METADATA["original"]["short_name"],
                            "predicted_key": pred_key,
                            "predicted_label": CLASS_DISPLAY_NAMES.get(pred_key, pred_key.title()),
                            "confidence": conf,
                            "prob_df": prob_df,
                        }
                    }
                    st.session_state["prediction_model_label"] = selected_model_label
                    st.session_state["prediction_error"] = None
                except Exception as exc:
                    st.session_state["active_mode"] = None
                    st.session_state["condition_predictions"] = {}
                    st.session_state["prediction_error"] = f"Prediction failed: {exc}"
            st.rerun()

        if apply_all_clicked:
            if uploaded_file is None:
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["prediction_error"] = "Please upload a flower image before clicking Apply All Filters & Predict."
            elif decode_error is not None or model_input_orig is None:
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["prediction_error"] = decode_error or "Could not preprocess the uploaded image."
            elif model is None:
                st.session_state["active_mode"] = None
                st.session_state["condition_predictions"] = {}
                st.session_state["prediction_error"] = "Trained CNN checkpoint is not loaded."
            else:
                try:
                    with st.spinner("Applying Low-Pass, High-Pass, and Band-Pass filters and running CNN inference on all 4 images..."):
                        if (
                            st.session_state["cached_views_digest"] != file_digest
                            or not st.session_state["cached_filtered_views"]
                        ):
                            views = compute_all_filtered_views(model_input_orig, filters_cfg)
                            st.session_state["cached_filtered_views"] = views
                            st.session_state["cached_views_digest"] = file_digest
                        else:
                            views = st.session_state["cached_filtered_views"]

                        batch_results = predict_flower_batch(
                            model,
                            [views[cond]["tensor"] for cond in FILTER_CONDITIONS],
                            classes,
                        )
                        all_preds: Dict[str, Dict[str, Any]] = {}
                        for cond, (pred_key, conf, prob_df) in zip(FILTER_CONDITIONS, batch_results):
                            all_preds[cond] = {
                                "condition": cond,
                                "condition_label": FILTER_METADATA[cond]["short_name"],
                                "predicted_key": pred_key,
                                "predicted_label": CLASS_DISPLAY_NAMES.get(pred_key, pred_key.title()),
                                "confidence": conf,
                                "prob_df": prob_df,
                            }
                    st.session_state["active_mode"] = "all_filters"
                    st.session_state["condition_predictions"] = all_preds
                    st.session_state["prediction_model_label"] = selected_model_label
                    st.session_state["prediction_error"] = None
                except Exception as exc:
                    st.session_state["active_mode"] = None
                    st.session_state["condition_predictions"] = {}
                    st.session_state["prediction_error"] = f"Filtered prediction failed: {exc}"
            st.rerun()

if st.session_state.get("prediction_error"):
    st.warning(st.session_state["prediction_error"], title="Attention", icon=":material/warning:")

active_mode = st.session_state.get("active_mode")
preds_map: Dict[str, Dict[str, Any]] = st.session_state.get("condition_predictions", {})

# --- Mode 1 Output: Original Unfiltered Prediction Only (No Filtered Images Shown) ---
if active_mode == "original" and "original" in preds_map and model_input_orig is not None:
    orig_pred = preds_map["original"]
    with st.container(border=True):
        st.subheader("Original image prediction result", icon=":material/analytics:")
        st.caption(
            f"Model used: **{st.session_state.get('prediction_model_label', selected_model_label)}** · "
            f"Input: unfiltered `160 × 160` RGB (`{uploaded_name}`)"
        )
        m1, m2 = st.columns(2)
        m1.metric("Predicted flower", orig_pred["predicted_label"], border=True, height="stretch")
        m2.metric("Prediction confidence", f"{orig_pred['confidence'] * 100:.2f}%", border=True, height="stretch")

        prob_df = orig_pred["prob_df"]
        c_left, c_right = st.columns([1.0, 1.2], gap="medium")
        with c_left:
            st.dataframe(
                prob_df[["Category", "Confidence (%)"]],
                hide_index=True,
                alt=f"Class probability breakdown predicting {orig_pred['predicted_label']} on the original image",
            )
        with c_right:
            chart_df = prob_df.iloc[::-1].reset_index(drop=True)
            st.echarts_chart(
                {
                    "tooltip": {
                        "trigger": "axis",
                        "axisPointer": {"type": "shadow"},
                        "valueFormatter": "percent",
                    },
                    "grid": {"left": "22%", "right": "10%", "top": "8%", "bottom": "12%"},
                    "dataset": {"source": chart_df[["Category", "Probability"]]},
                    "xAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "Probability", "y": "Category"},
                            "label": {"show": True, "position": "right", "formatter": "percent"},
                        }
                    ],
                },
                height=240,
                key="original_probability_chart",
                alt=(
                    f"Softmax probabilities on original image predicting {orig_pred['predicted_label']} "
                    f"at {orig_pred['confidence'] * 100:.1f}%"
                ),
            )

# --- Mode 2 Output: All 4 Filtered Images + Comparison ---
filtered_views = st.session_state.get("cached_filtered_views", {})
if (
    active_mode == "all_filters"
    and filtered_views
    and st.session_state.get("cached_views_digest") == file_digest
    and uploaded_name is not None
):
    with st.container(border=True):
        st.subheader("Visual comparison: original & filtered 160 × 160 CNN inputs", icon=":material/compare:")
        st.caption(
            "Every image shown below is the exact 160 × 160 RGB representation passed into the CNN. "
            "High-pass and band-pass FFT responses are mapped with train-split calibrated α around mid-gray (0.5)."
        )

        grid_cols = st.columns(4, gap="small")
        stem = Path(uploaded_name).stem

        for col, cond in zip(grid_cols, FILTER_CONDITIONS):
            meta_c = FILTER_METADATA[cond]
            view_c = filtered_views[cond]
            with col.container(border=True, height="stretch"):
                st.markdown(f"**{meta_c['label']}**")
                st.image(
                    view_c["preview"],
                    caption=f"{meta_c['short_name']} (160 × 160 RGB)",
                    alt=f"{meta_c['label']} visualization for {uploaded_name}",
                    width="stretch",
                )
                st.caption(meta_c["description"])

                if cond in preds_map:
                    p = preds_map[cond]
                    st.metric(
                        f"{meta_c['short_name']} prediction",
                        p["predicted_label"],
                        delta=f"{p['confidence'] * 100:.2f}% confidence",
                        delta_color="off",
                        border=True,
                    )

                st.space("stretch")
                st.download_button(
                    f"Download {meta_c['short_name']} PNG",
                    data=view_c["png_bytes"],
                    file_name=f"{stem}_{cond}_160x160.png",
                    mime="image/png",
                    key=f"download_{cond}",
                    icon=":material/download:",
                    width="stretch",
                )

    if preds_map:
        with st.container(border=True):
            st.subheader("CNN prediction comparison across filter conditions", icon=":material/analytics:")
            st.caption(
                f"Model used: **{st.session_state.get('prediction_model_label', selected_model_label)}** · "
                f"Uploaded image: `{uploaded_name}`"
            )

            comp_rows = []
            prob_wide_rows = []
            for cond in FILTER_CONDITIONS:
                if cond in preds_map:
                    p = preds_map[cond]
                    comp_rows.append(
                        {
                            "Condition": FILTER_METADATA[cond]["label"],
                            "Predicted Flower": p["predicted_label"],
                            "Top Confidence (%)": round(p["confidence"] * 100.0, 2),
                        }
                    )
                    row_dict: Dict[str, Any] = {"Condition": FILTER_METADATA[cond]["short_name"]}
                    for _, r in p["prob_df"].iterrows():
                        row_dict[r["Category"]] = round(float(r["Probability"]), 4)
                    prob_wide_rows.append(row_dict)

            comp_df = pd.DataFrame(comp_rows)
            prob_wide_df = pd.DataFrame(prob_wide_rows)

            c_left, c_right = st.columns([1.0, 1.2], gap="medium")
            with c_left:
                st.markdown("**Predicted class & confidence per filter**")
                st.dataframe(
                    comp_df,
                    hide_index=True,
                    alt="Comparison of CNN predicted flower and confidence across original, low-pass, high-pass, and band-pass inputs",
                )

            with c_right:
                st.markdown("**Class confidence profile by filter condition**")
                cat_names = [CLASS_DISPLAY_NAMES.get(c, c.title()) for c in classes]
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent"},
                        "grid": {"left": "10%", "right": "5%", "top": "18%", "bottom": "12%"},
                        "dataset": {"source": prob_wide_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
                        "series": [
                            {"type": "bar", "name": cat, "encode": {"x": "Condition", "y": cat}}
                            for cat in cat_names
                        ],
                    },
                    height=310,
                    key="filter_comparison_chart",
                    alt="Grouped bar chart comparing predicted flower class probabilities across Original, Low-Pass, High-Pass, and Band-Pass inputs",
                )

# --- Project & Model Details ---
with st.container(border=True):
    st.subheader("Model information & project details", icon=":material/info:")

    info_cols = st.columns(4)
    info_cols[0].metric("Architecture", "4-block Custom CNN", border=True, height="stretch")
    info_cols[1].metric(
        "Trainable parameters",
        f"{params_info.get('trainable_params', 616421):,}",
        border=True,
        height="stretch",
    )
    info_cols[2].metric(
        "Best val loss",
        f"{results_info.get('best_val_loss', 0.5477):.4f}",
        border=True,
        height="stretch",
    )
    info_cols[3].metric(
        "Val accuracy (best ckpt)",
        f"{results_info.get('val_accuracy_at_best_val_loss', 0.7855) * 100:.2f}%",
        border=True,
        height="stretch",
    )

    detail_tab, arch_tab = st.tabs(
        ["Project & filtering methodology", "Architecture & training details"],
        on_change="rerun",
    )
    if detail_tab.open:
        with detail_tab:
            st.markdown(
                f"- **Research title:** {cfg['project']['title']}\n"
                f"- **Training paradigm:** Custom CNN trained strictly from scratch (`pretrained = false`, He-normal initialization)\n"
                f"- **Dataset:** Deduplicated TensorFlow Flowers (`3,666` unique images; `2,566` train / `550` validation / `550` held-out test, `SEED = {cfg['project']['random_seed']}`)\n"
                f"- **Implemented frequency filters:** Low-Pass (`cv2.GaussianBlur`, `σ = {filters_cfg['low_pass']['sigma']}`), "
                f"High-Pass (`2D FFT Gaussian`, `D0 = {filters_cfg['high_pass']['cutoff_d0']}`, train-calibrated `α = {hp_alpha}`), "
                f"and Band-Pass (`2D FFT DoG`, `D_low = {filters_cfg['band_pass']['low_cutoff_d0']}`, `D_high = {filters_cfg['band_pass']['high_cutoff_d0']}`, train-calibrated `α = {bp_alpha}`).\n"
                f"- **Held-out test set status:** Evaluated separately after training and filter calibration using all `550` held-out test images.\n"
                f"Evaluation includes accuracy, macro precision, macro recall, macro F1-score, and confusion matrices for both CNN models across all four image conditions."
            )
    if arch_tab.open:
        with arch_tab:
            blocks = model_cfg["conv_blocks"]
            arch_rows = [
                {
                    "Stage": f"Conv Block {idx}",
                    "Layers": f"{b['layers']} × [Conv2D({b['filters']}, 3×3) + BatchNorm + ReLU] + MaxPool(2×2) + Dropout({b['dropout']})",
                }
                for idx, b in enumerate(blocks, start=1)
            ]
            arch_rows.append(
                {
                    "Stage": "Classification Head",
                    "Layers": (
                        f"GlobalAveragePooling2D → Dense({model_cfg['dense_units']}, ReLU) "
                        f"→ Dropout({model_cfg['head_dropout']}) → Dense({len(classes)}, Softmax)"
                    ),
                }
            )
            st.table(
                pd.DataFrame(arch_rows),
                alt="Layer-by-layer summary of the 4-block custom CNN architecture",
            )
            st.caption(
                f"Optimizer: Adam (initial LR {train_cfg['learning_rate']}), "
                f"loss: sparse categorical cross-entropy, batch size: {train_cfg['batch_size']}, "
                f"baseline epochs completed: {baseline_summary.get('results', {}).get('epochs_completed', 40)}/{train_cfg['epochs']}."
            )
st.markdown(
    """
    <div style="text-align: center; padding: 20px; color: gray;">
        <p>Computer Science | AI & Machine Learning</p>
        <p>© 2026 Medhanit Getaneh</p>
    </div>
    """,
    unsafe_allow_html=True
)
