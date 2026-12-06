"""Load trusted project checkpoints and predict on one uploaded image."""

from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps


class InferenceError(RuntimeError):
    """A user-displayable error while loading a model or predicting."""


def _load_training_pipeline() -> Any:
    source = Path(__file__).resolve().parent / "Notebooks" / "kaggle_solution.py"
    if not source.is_file():
        raise InferenceError(f"Training pipeline not found: {source}")
    module_name = "surfaceguard_kaggle_pipeline"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise InferenceError(f"Could not load the training pipeline at {source}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


PIPELINE = _load_training_pipeline()
CLASSES = tuple(PIPELINE.CLASSES)
HEIGHT, WIDTH = PIPELINE.HEIGHT, PIPELINE.WIDTH


def _load_checkpoint_models(paths: tuple[Path, ...], device: torch.device) -> list:
    try:
        models = PIPELINE.load_models([str(path) for path in paths], device)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        pickle.UnpicklingError,
    ) as exc:
        raise InferenceError(
            "Could not load a checkpoint. Use checkpoints produced by this project "
            "and check that each file matches the selected architecture."
        ) from exc
    input_modes = {settings[3] for settings in models}
    if len(input_modes) != 1:
        raise InferenceError("All checkpoints in an ensemble must use the same input mode.")
    return models


class SegmentationPredictor:
    """Predict per-class probability masks from one or more local checkpoints."""

    def __init__(
        self,
        checkpoint_paths: tuple[str, ...],
        calibration_path: str | None = None,
    ):
        paths = tuple(Path(item).expanduser().resolve() for item in checkpoint_paths)
        if not paths:
            raise InferenceError("Select at least one trained checkpoint.")
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise InferenceError("Checkpoint file(s) not found: " + ", ".join(missing))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = _load_checkpoint_models(paths, self.device)
        self.grayscale_input = self.models[0][3]
        self.checkpoint_names = [
            path.stem.removesuffix("_best") for path in paths
        ]
        self.thresholds = np.mean([item[1] for item in self.models], axis=0).astype(float)
        self.min_areas = np.rint(
            np.mean([item[2] for item in self.models], axis=0)
        ).astype(int)

        if calibration_path:
            path = Path(calibration_path).expanduser().resolve()
            if not path.is_file():
                raise InferenceError(f"Calibration file not found: {path}")
            try:
                calibration = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise InferenceError(f"Could not read calibration file: {path}") from exc
            if not isinstance(calibration, dict) or not {
                "model_names",
                "thresholds",
                "min_areas",
            }.issubset(calibration):
                raise InferenceError(
                    "Calibration JSON must include model_names, thresholds, and min_areas."
                )
            expected = sorted(self.checkpoint_names)
            actual = sorted(calibration.get("model_names", []))
            if expected != actual:
                raise InferenceError(
                    "The calibration file does not match the selected checkpoints."
                )
            try:
                self.thresholds = np.asarray(calibration["thresholds"], dtype=float)
                self.min_areas = np.asarray(calibration["min_areas"], dtype=int)
            except (TypeError, ValueError) as exc:
                raise InferenceError("Calibration thresholds or areas are invalid.") from exc

        if self.thresholds.shape != (len(CLASSES),):
            raise InferenceError("Checkpoints must provide four class thresholds.")
        if self.min_areas.shape != (len(CLASSES),) or np.any(self.min_areas < 0):
            raise InferenceError("Checkpoints must provide four non-negative minimum areas.")
        if not np.isfinite(self.thresholds).all() or np.any(
            (self.thresholds < 0) | (self.thresholds > 1)
        ):
            raise InferenceError("Checkpoint thresholds must be between 0 and 1.")

    def predict(self, image: Image.Image, tta: bool = True) -> np.ndarray:
        """Return probabilities shaped (4, 128, 800)."""
        resized = ImageOps.exif_transpose(image).resize(
            (WIDTH, HEIGHT), Image.Resampling.BILINEAR
        )
        if self.grayscale_input:
            pixels = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0
            mean = float(PIPELINE.GRAY_MEAN.item())
            std = float(PIPELINE.GRAY_STD.item())
            pixels = ((pixels - mean) / std)[None, :, :]
            pixels = np.repeat(pixels, 3, axis=0)
        else:
            pixels = np.asarray(resized.convert("RGB"), dtype=np.float32) / 255.0
            pixels = (pixels.transpose(2, 0, 1) - PIPELINE.MEAN.numpy()) / PIPELINE.STD.numpy()

        batch = torch.from_numpy(np.ascontiguousarray(pixels)).unsqueeze(0).to(self.device)
        probability_sum = None
        with torch.inference_mode():
            for model, _, _, _ in self.models:
                probabilities = PIPELINE.predict_probabilities(model, batch, tta=tta)
                probability_sum = (
                    probabilities
                    if probability_sum is None
                    else probability_sum + probabilities
                )
        if probability_sum is None:
            raise InferenceError("No model produced a prediction.")
        result = (probability_sum / len(self.models))[0].detach().cpu().numpy()
        if result.shape != (len(CLASSES), HEIGHT, WIDTH):
            raise InferenceError(f"Unexpected model output shape: {result.shape}")
        return result
