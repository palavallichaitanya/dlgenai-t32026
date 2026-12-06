"""Streamlit interface for local single-image defect segmentation."""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

import inference
import postprocess as pp

st.set_page_config(
    page_title="SurfaceGuard AI | Defect Segmentation",
    page_icon="🔎",
    layout="wide",
)

st.title("SurfaceGuard AI")
st.caption("Industrial surface defect segmentation | Four pixel-level defect masks")
st.info(
    "This demo runs local project checkpoints. No model weights are bundled; "
    "provide a trusted checkpoint created by this project."
)

with st.sidebar:
    st.header("Model settings")
    default_checkpoints = os.environ.get("SURFACEGUARD_CHECKPOINTS", "")
    checkpoint_text = st.text_area(
        "Trusted checkpoint path(s)",
        value=default_checkpoints,
        help="Enter one local .pth file path per line. Multiple paths are averaged.",
        placeholder="checkpoints/deeplab_resnet50_best.pth",
    )
    calibration_path = st.text_input(
        "Optional ensemble calibration JSON",
        value=os.environ.get("SURFACEGUARD_CALIBRATION", ""),
        help="Use the calibration file produced for this exact checkpoint ensemble.",
    )
    tta = st.checkbox("Use four-way flip test-time augmentation", value=True)
    threshold_offset = st.slider(
        "Threshold offset (lower detects more)",
        min_value=-0.30,
        max_value=0.30,
        value=0.0,
        step=0.01,
    )
    area_multiplier = st.slider(
        "Minimum-area multiplier",
        min_value=0.0,
        max_value=5.0,
        value=1.0,
        step=0.1,
    )
    enabled_classes = set(st.multiselect(
        "Classes to report",
        options=list(pp.CLASSES),
        default=list(pp.CLASSES),
    ))

checkpoint_paths = tuple(
    line.strip().strip('"')
    for line in checkpoint_text.replace(",", "\n").splitlines()
    if line.strip()
)


@st.cache_resource(show_spinner=False, max_entries=4)
def cached_predictor(checkpoint_fingerprints, calibration_fingerprint):
    paths = tuple(path for path, _ in checkpoint_fingerprints)
    calibration = calibration_fingerprint[0] or None
    return inference.SegmentationPredictor(paths, calibration)


uploaded = st.file_uploader(
    "Upload an industrial surface image",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
    help="Images are resized to 800 × 128 for this model. Very different aspect ratios may reduce reliability.",
)

if not checkpoint_paths:
    st.warning(
        "No checkpoint path is configured. Train a model first, then enter its `.pth` "
        "path in the sidebar. The app does not download or execute arbitrary model files."
    )

if uploaded is not None:
    try:
        image = pp.load_uploaded_image(uploaded.getvalue(), uploaded.name)
    except pp.InputImageError as exc:
        st.error(str(exc))
        st.stop()

    width, height = image.size
    aspect_ratio = width / height
    if not 5.0 <= aspect_ratio <= 7.5:
        st.warning(
            f"Uploaded image is {width} × {height} (aspect ratio {aspect_ratio:.1f}:1); "
            "the model was trained on 800 × 128 strips."
        )

    if st.button("Analyze image", type="primary", disabled=not checkpoint_paths):
        resolved_paths = tuple(
            str(Path(path).expanduser().resolve()) for path in checkpoint_paths
        )
        path_fingerprints = tuple(
            (path, Path(path).stat().st_mtime_ns if Path(path).is_file() else -1)
            for path in resolved_paths
        )
        calibration = str(Path(calibration_path).expanduser().resolve()) if calibration_path else ""
        calibration_fingerprint = (
            (calibration, Path(calibration).stat().st_mtime_ns)
            if calibration and Path(calibration).is_file()
            else (calibration, -1)
        )
        try:
            with st.spinner("Loading checkpoint(s) and predicting..."):
                predictor = cached_predictor(
                    path_fingerprints,
                    calibration_fingerprint,
                )
                probabilities = predictor.predict(image, tta=tta)
                adjusted_thresholds = [
                    float(max(0.05, min(0.95, threshold - threshold_offset)))
                    for threshold in predictor.thresholds
                ]
                adjusted_areas = [
                    int(round(area * area_multiplier))
                    for area in predictor.min_areas
                ]
                prediction = pp.apply_thresholds(
                    probabilities,
                    adjusted_thresholds,
                    adjusted_areas,
                    enabled_classes=enabled_classes,
                )
                overlay = pp.create_overlay(image, prediction.masks)
        except (inference.InferenceError, OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
        else:
            original_col, overlay_col = st.columns(2)
            original_col.image(
                image.resize((pp.WIDTH, pp.HEIGHT)),
                caption="Resized input",
                use_container_width=True,
            )
            overlay_col.image(overlay, caption="Predicted masks", use_container_width=True)

            rows = []
            for index, class_name in enumerate(pp.CLASSES):
                mask = prediction.masks[index]
                area = int(mask.sum())
                confidence = float(probabilities[index][mask].mean()) if area else 0.0
                rows.append({
                    "Defect type": class_name,
                    "Detected": bool(area),
                    "Pixels": area,
                    "Image area (%)": round(100.0 * area / (pp.HEIGHT * pp.WIDTH), 3),
                    "Mean probability in mask": round(confidence, 4),
                    "Threshold": round(adjusted_thresholds[index], 3),
                })
            st.subheader("Per-class results")
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption(
                "The single-image export contains image_id, defect_type, and mask_rle. "
                "Use the batch CLI to create the full Kaggle template with its ID column."
            )

            image_id = Path(uploaded.name).stem or "uploaded_image"
            submission = pd.DataFrame([
                {
                    "image_id": image_id,
                    "defect_type": class_name,
                    "mask_rle": prediction.rle[index],
                }
                for index, class_name in enumerate(pp.CLASSES)
            ])
            st.download_button(
                "Download single-image RLE CSV",
                data=submission.to_csv(index=False).encode("utf-8"),
                file_name=f"{image_id}_predictions.csv",
                mime="text/csv",
            )

            archive = io.BytesIO()
            with zipfile.ZipFile(archive, mode="w", compression=zipfile.ZIP_DEFLATED) as bundle:
                overlay_buffer = io.BytesIO()
                overlay.save(overlay_buffer, format="PNG")
                bundle.writestr("overlay.png", overlay_buffer.getvalue())
                for index, class_name in enumerate(pp.CLASSES):
                    mask_image = (prediction.masks[index].astype("uint8") * 255)
                    mask_buffer = io.BytesIO()
                    Image.fromarray(mask_image).save(mask_buffer, format="PNG")
                    bundle.writestr(f"masks/{class_name}.png", mask_buffer.getvalue())
                bundle.writestr("predictions.csv", submission.to_csv(index=False))
            st.download_button(
                "Download masks and overlay (ZIP)",
                data=archive.getvalue(),
                file_name=f"{image_id}_segmentation.zip",
                mime="application/zip",
            )
