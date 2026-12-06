"""Image validation, mask thresholding, RLE, and visualization helpers."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage

HEIGHT, WIDTH = 128, 800
CLASSES = ("defect_a", "defect_b", "defect_c", "defect_d")
COLORS = (
    (180, 62, 130),
    (45, 122, 200),
    (230, 160, 30),
    (120, 80, 190),
)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_SIDE = 4096


class InputImageError(ValueError):
    """An uploaded image that cannot safely be processed."""


@dataclass(frozen=True)
class PredictionMasks:
    masks: np.ndarray
    rle: tuple[str, ...]


def load_uploaded_image(raw: bytes, filename: str) -> Image.Image:
    if not raw:
        raise InputImageError("The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise InputImageError("The image must be no larger than 10 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            image = ImageOps.exif_transpose(opened)
            width, height = image.size
            if max(width, height) > MAX_IMAGE_SIDE:
                raise InputImageError("Image dimensions exceed the supported size.")
            image.load()
            return image.convert("RGB")
    except InputImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InputImageError(
            f"Could not read {filename!r} as a valid image."
        ) from exc


def encode_rle(mask: np.ndarray) -> str:
    """Encode a 2D mask using the competition's 1-based column-major RLE."""
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}.")
    pixels = np.asarray(mask, dtype=np.uint8).T.reshape(-1)
    padded = np.concatenate(([0], pixels, [0]))
    edges = np.flatnonzero(padded[1:] != padded[:-1]) + 1
    edges[1::2] -= edges[::2]
    return " ".join(str(int(value)) for value in edges)


def decode_rle(encoded: str, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """Decode 1-based column-major RLE, rejecting malformed or out-of-range runs."""
    values = str(encoded or "").split()
    if len(values) % 2:
        raise ValueError("RLE must contain start/length pairs.")
    mask = np.zeros(height * width, dtype=np.uint8)
    for index in range(0, len(values), 2):
        try:
            start = int(values[index]) - 1
            length = int(values[index + 1])
        except ValueError as exc:
            raise ValueError("RLE values must be integers.") from exc
        end = start + length
        if start < 0 or length <= 0 or end > mask.size:
            raise ValueError("RLE run falls outside the mask dimensions.")
        mask[start:end] = 1
    return mask.reshape(width, height).T.astype(bool)


def _remove_small_components(mask: np.ndarray, minimum_area: int) -> np.ndarray:
    if minimum_area <= 1 or not mask.any():
        return mask.astype(bool, copy=False)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    areas = np.bincount(labels.ravel())
    keep = areas >= minimum_area
    keep[0] = False
    return keep[labels]


def apply_thresholds(
    probabilities: np.ndarray,
    thresholds: np.ndarray | list[float],
    minimum_areas: np.ndarray | list[int],
    enabled_classes: set[str] | None = None,
) -> PredictionMasks:
    if probabilities.shape != (len(CLASSES), HEIGHT, WIDTH):
        raise ValueError(
            f"Expected probability maps shaped {(len(CLASSES), HEIGHT, WIDTH)}, "
            f"got {probabilities.shape}."
        )
    threshold_values = np.asarray(thresholds, dtype=float)
    area_values = np.asarray(minimum_areas, dtype=int)
    if threshold_values.shape != (len(CLASSES),) or not np.isfinite(threshold_values).all():
        raise ValueError("Provide one finite threshold for each defect class.")
    if np.any((threshold_values < 0) | (threshold_values > 1)):
        raise ValueError("Thresholds must be between 0 and 1.")
    if area_values.shape != (len(CLASSES),) or np.any(area_values < 0):
        raise ValueError("Provide one non-negative minimum area for each defect class.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Probability maps contain non-finite values.")

    enabled = set(CLASSES) if enabled_classes is None else enabled_classes
    unknown = enabled.difference(CLASSES)
    if unknown:
        raise ValueError(f"Unknown defect class(es): {sorted(unknown)}")
    masks = np.zeros((len(CLASSES), HEIGHT, WIDTH), dtype=bool)
    for index, name in enumerate(CLASSES):
        if name in enabled:
            candidate = probabilities[index] >= threshold_values[index]
            masks[index] = _remove_small_components(candidate, int(area_values[index]))
    rle = tuple(encode_rle(mask) or " " for mask in masks)
    return PredictionMasks(masks=masks, rle=rle)


def create_overlay(image: Image.Image, masks: np.ndarray, alpha: float = 0.42) -> Image.Image:
    if masks.shape != (len(CLASSES), HEIGHT, WIDTH):
        raise ValueError(f"Unexpected mask tensor shape: {masks.shape}")
    base = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
    pixels = np.asarray(base, dtype=np.float32).copy()
    for index, color in enumerate(COLORS):
        current = masks[index]
        if current.any():
            pixels[current] = pixels[current] * (1.0 - alpha) + np.asarray(color) * alpha
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
