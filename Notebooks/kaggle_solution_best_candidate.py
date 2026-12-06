"""Train and submit multilabel segmentation models for SurfaceGuard AI.

Pipeline overview:
1. Read the annotation table and decode each defect mask from column-major RLE.
2. Build image-level targets and create a reproducible split, stratified when labels permit.
3. Train one selected segmentation model or all three models with imbalance-aware loss.
4. Select a checkpoint, tune class thresholds and component areas on validation data.
5. Predict test masks, validate the submission structure, and write a Kaggle CSV.

The implementation is grouped below by data preparation, models, metrics, training,
submission generation, and command-line orchestration. The default model is `all`;
pass `--model deeplab_resnet50` to run only the strongest documented single-model
candidate. The recorded 0.69660 leaderboard result is not confirmed to come from
this exact script configuration.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models

# The model head emits one independent binary mask for each competition category.
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
HEIGHT, WIDTH = 128, 800
# Default RGB normalization used by all model input pipelines.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
GRAY_MEAN = MEAN.mean().view(1, 1, 1)
GRAY_STD = STD.mean().view(1, 1, 1)
# The course minimum is three distinct models: one scratch and two pretrained options.
MODEL_NAMES = ("unet_scratch", "unet_resnet18", "deeplab_resnet50")
DEFAULT_DATA_ROOT = Path("/kaggle/input/competitions/industrial-surface-defect-detection/public")
DEFAULT_WANDB_PROJECT = "surfaceguard-industrial-surface-anomaly-segmentation"
WANDB_SECRET_NAME = "WANDB_API_KEY"
DEFAULT_MODEL = "all"


# 1. Configuration and reproducibility
def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators for comparable runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_kaggle_wandb_secret() -> bool:
    """Load the optional W&B API key from Kaggle Secrets without printing it."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    if not Path("/kaggle").is_dir():
        return False
    try:
        from kaggle_secrets import UserSecretsClient

        api_key = UserSecretsClient().get_secret(WANDB_SECRET_NAME)
    except Exception:
        print(
            f"W&B secret {WANDB_SECRET_NAME!r} is unavailable. "
            "Enable notebook access to this Kaggle secret to upload runs."
        )
        return False
    if not api_key:
        return False
    os.environ["WANDB_API_KEY"] = api_key
    return True


def find_data_root(value: str | None) -> Path:
    """Find the competition directory, or raise with the expected layout."""
    candidates = []
    if value:
        candidates.append(Path(value))
    script_path = globals().get("__file__")
    if script_path:
        here = Path(script_path).resolve().parent
        candidates.extend([here, here / "public"])
    candidates.extend([DEFAULT_DATA_ROOT, Path.cwd(), Path.cwd() / "public"])
    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        candidates.extend(kaggle_root.glob("*"))
        candidates.extend(kaggle_root.glob("*/*"))
    for candidate in candidates:
        for root in (candidate, candidate / "public"):
            if (root / "train.csv").is_file() and (root / "train").is_dir():
                return root
    raise FileNotFoundError("Pass --data-root to the directory containing train.csv, train/, and test/.")


def decode_rle(encoded: object, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    """Decode the competition's column-major run-length encoding into a binary mask."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(encoded, str) or not encoded.strip():
        return mask.reshape((height, width), order="F")
    values = np.asarray(encoded.split(), dtype=np.int64)
    # Kaggle RLE starts are one-based; NumPy indexes from zero.
    starts, lengths = values[0::2] - 1, values[1::2]
    for start, length in zip(starts, lengths):
        first = max(int(start), 0)
        last = min(int(start + length), mask.size)
        if last > first:
            mask[first:last] = 1
    return mask.reshape((height, width), order="F")


def encode_rle(mask: np.ndarray) -> str:
    """Encode a binary mask into the competition's column-major RLE string."""
    pixels = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    padded = np.concatenate(([0], pixels, [0]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts, lengths = changes[0::2] + 1, changes[1::2] - changes[0::2]
    return " ".join(f"{start} {length}" for start, length in zip(starts, lengths))


def image_target_table(csv_path: Path) -> pd.DataFrame:
    """Pivot long-form annotations into one row per image and one RLE column per class."""
    annotations = pd.read_csv(csv_path).fillna({"mask_rle": ""})
    dimensions = annotations[["height", "width"]].drop_duplicates()
    if len(dimensions) != 1:
        raise ValueError(f"Expected a single image size, found {dimensions.to_dict('records')}")
    height, width = dimensions.iloc[0].astype(int)
    if (height, width) != (HEIGHT, WIDTH):
        raise ValueError(f"Expected {WIDTH}x{HEIGHT}; CSV reports {width}x{height}.")
    table = annotations.pivot(index="image_id", columns="defect_type", values="mask_rle")
    return table.reindex(columns=CLASSES, fill_value="").fillna("").reset_index()


def presence_signature(row: pd.Series) -> str:
    """Return a four-bit label-presence key used to stratify train/validation data."""
    return "".join(
        "1" if isinstance(row[name], str) and row[name].strip() else "0"
        for name in CLASSES
    )


# 2. Dataset and preprocessing
class SurfaceDataset(Dataset):
    """Load an image and its multilabel segmentation target from disk.

    Images become float tensors shaped (3, H, W). Labeled samples also return
    four masks shaped (4, H, W), one for each entry in ``CLASSES``.
    """

    def __init__(
        self,
        image_dir: Path,
        records: pd.DataFrame,
        training: bool,
        include_masks: bool = True,
        grayscale_input: bool = False,
    ):
        self.image_dir = image_dir
        self.records = records.reset_index(drop=True)
        self.training = training
        self.include_masks = include_masks
        self.grayscale_input = grayscale_input

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        """Return a normalized image and, when requested, its four binary masks."""
        row = self.records.iloc[index]
        image_id = str(row["image_id"])
        with Image.open(self.image_dir / f"{image_id}.jpg") as source:
            image = source.convert("L" if self.grayscale_input else "RGB")
            if image.size != (WIDTH, HEIGHT):
                image = image.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
            image_array = np.asarray(image, dtype=np.float32) / 255.0
        # Keep three channels for pretrained backbones, even for grayscale inputs.
        if self.grayscale_input:
            image_tensor = (torch.from_numpy(image_array).unsqueeze(0) - GRAY_MEAN) / GRAY_STD
            image_tensor = image_tensor.repeat(3, 1, 1)
        else:
            image_tensor = (torch.from_numpy(image_array).permute(2, 0, 1) - MEAN) / STD
        if not self.include_masks:
            return image_tensor, image_id
        masks = np.stack([decode_rle(row[name]) for name in CLASSES])
        mask_tensor = torch.from_numpy(masks.astype(np.float32))
        if self.training:
            # Apply identical geometric transforms to pixels and masks.
            if random.random() < 0.5:
                image_tensor, mask_tensor = image_tensor.flip(-1), mask_tensor.flip(-1)
            if random.random() < 0.5:
                image_tensor, mask_tensor = image_tensor.flip(-2), mask_tensor.flip(-2)
            if random.random() < 0.5:
                brightness = random.uniform(0.85, 1.15)
                offset = random.uniform(-0.08, 0.08)
                image_tensor = (image_tensor * brightness + offset).clamp(-2.2, 2.6)
        return image_tensor, mask_tensor


# 3. Segmentation model architectures
class ConvBlock(nn.Module):
    """Two convolution, batch-normalization, and ReLU layers."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform a feature map without changing its spatial dimensions."""
        return self.block(x)


class ScratchUNet(nn.Module):
    """U-Net encoder/decoder built from scratch with skip connections."""

    def __init__(self, out_channels: int = 4):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1, self.enc2 = ConvBlock(3, 32), ConvBlock(32, 64)
        self.enc3, self.enc4 = ConvBlock(64, 128), ConvBlock(128, 256)
        self.center = ConvBlock(256, 512)
        self.dec4, self.dec3 = ConvBlock(768, 256), ConvBlock(384, 128)
        self.dec2, self.dec1 = ConvBlock(192, 64), ConvBlock(96, 32)
        self.output = nn.Conv2d(32, out_channels, 1)

    @staticmethod
    def upsample(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Resize decoder features to match a same-scale encoder skip tensor."""
        return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return four raw per-pixel logits for a batch of RGB images."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        center = self.center(self.pool(e4))
        # Skip connections restore fine spatial detail from the encoder.
        d4 = self.dec4(torch.cat([self.upsample(center, e4), e4], 1))
        d3 = self.dec3(torch.cat([self.upsample(d4, e3), e3], 1))
        d2 = self.dec2(torch.cat([self.upsample(d3, e2), e2], 1))
        d1 = self.dec1(torch.cat([self.upsample(d2, e1), e1], 1))
        return self.output(d1)


class ResNetUNet(nn.Module):
    """U-Net decoder over ResNet-18 features, optionally initialized from ImageNet.

    If pretrained weights cannot be loaded, construction continues with a random
    ResNet-18 encoder; the warning must be checked before claiming transfer learning.
    """

    def __init__(self, pretrained: bool, out_channels: int = 4):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            encoder = models.resnet18(weights=weights)
        except Exception as exc:
            print(f"Pretrained ResNet-18 weights unavailable ({exc}); using random weights.")
            encoder = models.resnet18(weights=None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1, self.layer2 = encoder.layer1, encoder.layer2
        self.layer3, self.layer4 = encoder.layer3, encoder.layer4
        self.dec3, self.dec2 = ConvBlock(768, 256), ConvBlock(384, 128)
        self.dec1, self.dec0 = ConvBlock(192, 64), ConvBlock(128, 64)
        self.output = nn.Conv2d(64, out_channels, 1)

    @staticmethod
    def upsample(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Match decoder resolution to the selected ResNet feature map."""
        return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode at multiple scales, fuse skip features, and return four mask logits."""
        original_size = x.shape[-2:]
        stem = self.stem(x)
        level1 = self.layer1(self.pool(stem))
        level2 = self.layer2(level1)
        level3 = self.layer3(level2)
        level4 = self.layer4(level3)
        x = self.dec3(torch.cat([self.upsample(level4, level3), level3], 1))
        x = self.dec2(torch.cat([self.upsample(x, level2), level2], 1))
        x = self.dec1(torch.cat([self.upsample(x, level1), level1], 1))
        x = self.dec0(torch.cat([self.upsample(x, stem), stem], 1))
        x = F.interpolate(x, size=original_size, mode="bilinear", align_corners=False)
        return self.output(x)


class DeepLabResNet50(nn.Module):
    """DeepLabV3 segmentation model with an optionally pretrained ResNet-50 backbone.

    If pretrained backbone weights are unavailable, the model falls back to random
    initialization and prints a warning.
    """

    def __init__(self, pretrained: bool, out_channels: int = 4):
        super().__init__()
        backbone_weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        try:
            self.model = models.segmentation.deeplabv3_resnet50(
                weights=None, weights_backbone=backbone_weights, num_classes=out_channels, aux_loss=False
            )
        except Exception as exc:
            print(f"Pretrained ResNet-50 weights unavailable ({exc}); using random weights.")
            self.model = models.segmentation.deeplabv3_resnet50(
                weights=None, weights_backbone=None, num_classes=out_channels, aux_loss=False
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return DeepLab's four class-specific segmentation logits."""
        return self.model(x)["out"]


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Build one of the three supported segmentation architectures.

    ``unet_scratch`` has no pretrained encoder. The ResNet-based models request
    ImageNet encoder weights unless ``pretrained`` is false.
    """
    if name == "unet_scratch":
        return ScratchUNet()
    if name == "unet_resnet18":
        return ResNetUNet(pretrained)
    if name == "deeplab_resnet50":
        return DeepLabResNet50(pretrained)
    raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}.")


# 4. Training objective and probability inference
def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    positive_only_dice: bool = True,
    positive_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine pixel BCE with overlap-based Dice for multilabel mask prediction.

    BCE covers every pixel, including empty targets. By default Dice is averaged
    only across image/class pairs containing foreground, preventing numerous empty
    pairs from overwhelming rare positive defects. ``positive_weights`` scales the
    positive BCE term separately for each class.
    """
    logits = logits.float()
    targets = targets.float()
    pos_weight = None
    if positive_weights is not None:
        pos_weight = positive_weights.to(device=logits.device, dtype=logits.dtype).view(1, -1, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
    probabilities = logits.sigmoid()
    intersection = (probabilities * targets).sum(dim=(-2, -1))
    target_area = targets.sum(dim=(-2, -1))
    denominator = probabilities.sum(dim=(-2, -1)) + target_area
    dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
    if positive_only_dice:
        # Dice on empty pairs rewards never predicting rare classes; BCE handles those pairs.
        positive = target_area > 0
        dice_term = dice_loss[positive].mean() if positive.any() else logits.new_zeros(())
    else:
        dice_term = dice_loss.mean()
    return 0.5 * bce + 0.5 * dice_term


@torch.no_grad()
def predict_probabilities(model: nn.Module, images: torch.Tensor, tta: bool = False) -> torch.Tensor:
    """Convert logits to probabilities, optionally averaging four flip views.

    Each augmented prediction is flipped back before averaging so all outputs align
    with the original image coordinates.
    """
    flips = [(), (-1,), (-2,), (-2, -1)] if tta else [()]
    probability_sum = None
    for dimensions in flips:
        augmented = torch.flip(images, dimensions) if dimensions else images
        probabilities = model(augmented).sigmoid()
        if dimensions:
            probabilities = torch.flip(probabilities, dimensions)
        probability_sum = probabilities if probability_sum is None else probability_sum + probabilities
    return probability_sum / len(flips)


class ProbabilityEnsemble(nn.Module):
    """Average member probabilities while returning logits for shared evaluation code."""

    def __init__(self, ensemble_models: Iterable[nn.Module]):
        super().__init__()
        self.ensemble_models = nn.ModuleList(ensemble_models)
        if not self.ensemble_models:
            raise ValueError("An ensemble requires at least one model.")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Average member probabilities and convert them back to logits.

        Converting to logits lets the existing evaluation and threshold-tuning code
        apply sigmoid in the same way it does for a single model.
        """
        probabilities = torch.stack(
            [model(images).sigmoid() for model in self.ensemble_models]
        ).mean(dim=0)
        epsilon = torch.finfo(probabilities.dtype).eps
        return torch.logit(probabilities.clamp(epsilon, 1.0 - epsilon))


# 5. Validation metrics, threshold calibration, and mask cleanup
def filter_small_components(mask: np.ndarray, min_area: int, connectivity: int = 8) -> np.ndarray:
    """Remove connected regions below ``min_area`` using 4- or 8-neighbor connectivity."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    binary = np.asarray(mask, dtype=np.uint8)
    if min_area <= 1 or not binary.any():
        return binary
    structure = np.ones((3, 3), dtype=np.uint8) if connectivity == 8 else np.array(
        [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8
    )
    labels, component_count = ndimage.label(binary, structure=structure)
    if component_count == 0:
        return np.zeros_like(binary)
    areas = np.bincount(labels.ravel())
    keep = areas >= min_area
    keep[0] = False
    return keep[labels].astype(np.uint8)


def per_class_dice(class_dice: list[list[float]]) -> dict[str, float]:
    """Summarize positive-image Dice scores separately for each defect class."""
    return {
        f"dice_{name}": float(np.mean(scores)) if scores else float("nan")
        for name, scores in zip(CLASSES, class_dice)
    }


def presence_f1(
    true_positive: np.ndarray, false_positive: np.ndarray, false_negative: np.ndarray
) -> dict[str, float]:
    """Compute class-wise and macro F1 for image-level defect presence."""
    f1 = 2 * true_positive / np.maximum(2 * true_positive + false_positive + false_negative, 1)
    return {
        "macro_f1": float(f1.mean()),
        **{f"f1_{name}": float(value) for name, value in zip(CLASSES, f1)},
    }


def tuning_objective(
    dice_sum: np.ndarray,
    empty_pixel_fraction_sum: np.ndarray,
    empty_correct: np.ndarray,
    positive_count: int,
    empty_count: int,
    fp_objective: str,
) -> np.ndarray:
    """Score candidate post-processing settings against the selected validation objective.

    ``binary`` treats any foreground on an empty image/class pair as a false
    positive. ``pixel`` uses the competition's pixel-fraction penalty. Both retain
    the 70% positive Dice and 10% empty-accuracy terms.
    """
    positive_count, empty_count = max(positive_count, 1), max(empty_count, 1)
    if fp_objective == "binary":
        fp_term = 0.2 * empty_correct / empty_count
    else:
        fp_term = -0.2 * empty_pixel_fraction_sum / empty_count
    return 0.7 * dice_sum / positive_count + fp_term + 0.1 * empty_correct / empty_count


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5
) -> dict[str, float]:
    """Measure raw-mask Dice, empty-pair penalties, and image-level class F1.

    ``official_score`` uses the competition's 70/20/10 weighting. ``binary_fp_score``
    is the optional checkpoint-selection proxy used by default.
    """
    model.eval()
    positive_dice = []
    class_dice: list[list[float]] = [[] for _ in CLASSES]
    empty_pixel_fractions = []
    empty_count = empty_correct = 0
    true_positive, false_positive, false_negative = (np.zeros(len(CLASSES)) for _ in range(3))
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        predicted, truth = model(images).sigmoid() >= threshold, targets >= 0.5
        intersection = (predicted & truth).sum(dim=(-2, -1)).float()
        pred_area = predicted.sum(dim=(-2, -1)).float()
        true_area = truth.sum(dim=(-2, -1)).float()
        for sample in range(images.shape[0]):
            for category in range(len(CLASSES)):
                has_truth = bool(true_area[sample, category] > 0)
                has_prediction = bool(pred_area[sample, category] > 0)
                true_positive[category] += has_truth and has_prediction
                false_positive[category] += has_prediction and not has_truth
                false_negative[category] += has_truth and not has_prediction
                if has_truth:
                    score = (2 * intersection[sample, category]) / (
                        pred_area[sample, category] + true_area[sample, category]
                    )
                    positive_dice.append(float(score.item()))
                    class_dice[category].append(float(score.item()))
                else:
                    empty_count += 1
                    is_empty = pred_area[sample, category] == 0
                    empty_correct += int(is_empty.item())
                    empty_pixel_fractions.append(float(pred_area[sample, category].item()) / (HEIGHT * WIDTH))
    dice = float(np.mean(positive_dice)) if positive_dice else 0.0
    fp_score = 1.0 - float(np.mean(empty_pixel_fractions)) if empty_pixel_fractions else 1.0
    empty_accuracy = empty_correct / max(empty_count, 1)
    official_score = 0.7 * dice + 0.2 * fp_score + 0.1 * empty_accuracy
    return {
        "positive_dice": dice,
        "false_positive_score": fp_score,
        "empty_accuracy": empty_accuracy,
        "official_score": official_score,
        "binary_fp_score": 0.7 * dice + 0.3 * empty_accuracy,
        "score_proxy": official_score,
        **per_class_dice(class_dice),
        **presence_f1(true_positive, false_positive, false_negative),
    }


@torch.no_grad()
def evaluate_postprocessed(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float],
    min_areas: list[int],
    tta: bool = False,
) -> dict[str, float]:
    """Measure competition metrics after thresholds, TTA, and area filtering.

    This validation result uses the same held-out split used for tuning, so it can
    be optimistic and should not be presented as an unbiased test score.
    """
    model.eval()
    positive_dice = []
    class_dice: list[list[float]] = [[] for _ in CLASSES]
    empty_pixel_fractions = []
    empty_count = empty_correct = 0
    true_positive, false_positive, false_negative = (np.zeros(len(CLASSES)) for _ in range(3))

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        truth = (targets >= 0.5).cpu().numpy()
        probabilities = predict_probabilities(model, images, tta=tta).cpu().numpy()

        for sample_index in range(len(images)):
            for category in range(len(CLASSES)):
                predicted = filter_small_components(
                    probabilities[sample_index, category] >= thresholds[category],
                    min_areas[category],
                )
                actual = truth[sample_index, category]
                predicted_area = int(predicted.sum())
                actual_area = int(actual.sum())
                true_positive[category] += bool(actual_area and predicted_area)
                false_positive[category] += bool(predicted_area and not actual_area)
                false_negative[category] += bool(actual_area and not predicted_area)

                if actual_area:
                    intersection = int(np.logical_and(predicted, actual).sum())
                    score = 2.0 * intersection / (predicted_area + actual_area)
                    positive_dice.append(score)
                    class_dice[category].append(score)
                else:
                    empty_count += 1
                    empty_correct += int(predicted_area == 0)
                    empty_pixel_fractions.append(predicted_area / (HEIGHT * WIDTH))

    dice = float(np.mean(positive_dice)) if positive_dice else 0.0
    false_positive_score = (
        1.0 - float(np.mean(empty_pixel_fractions))
        if empty_pixel_fractions
        else 1.0
    )
    empty_accuracy = empty_correct / max(empty_count, 1)
    official_score = 0.7 * dice + 0.2 * false_positive_score + 0.1 * empty_accuracy
    return {
        "positive_dice": dice,
        "false_positive_score": false_positive_score,
        "empty_accuracy": empty_accuracy,
        "official_score": official_score,
        "binary_fp_score": 0.7 * dice + 0.3 * empty_accuracy,
        "score_proxy": official_score,
        **per_class_dice(class_dice),
        **presence_f1(true_positive, false_positive, false_negative),
    }


@torch.no_grad()
def tune_thresholds(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta: bool = False,
    fp_objective: str = "binary",
) -> list[float]:
    """Search validation probabilities for one decision threshold per defect class."""
    model.eval()
    candidates = np.arange(0.10, 0.901, 0.05)
    positive_dice_sum = np.zeros((len(CLASSES), len(candidates)), dtype=np.float64)
    positive_counts = np.zeros(len(CLASSES), dtype=np.int64)
    empty_correct = np.zeros((len(CLASSES), len(candidates)), dtype=np.int64)
    empty_counts = np.zeros(len(CLASSES), dtype=np.int64)
    empty_pixel_fraction_sum = np.zeros((len(CLASSES), len(candidates)), dtype=np.float64)
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        truth = (targets.to(device, non_blocking=True) >= 0.5).cpu().numpy()
        probabilities = predict_probabilities(model, images, tta=tta).cpu().numpy()
        for category in range(len(CLASSES)):
            true_area = truth[:, category].sum(axis=(1, 2))
            positives, negatives = true_area > 0, true_area == 0
            positive_counts[category] += int(positives.sum())
            empty_counts[category] += int(negatives.sum())
            for threshold_index, threshold in enumerate(candidates):
                predicted = probabilities[:, category] >= threshold
                pred_area = predicted.sum(axis=(1, 2))
                intersection = (predicted & truth[:, category]).sum(axis=(1, 2))
                if positives.any():
                    scores = (2 * intersection[positives]) / (
                        pred_area[positives] + true_area[positives]
                    )
                    positive_dice_sum[category, threshold_index] += scores.sum()
                if negatives.any():
                    is_empty = pred_area[negatives] == 0
                    empty_correct[category, threshold_index] += is_empty.sum()
                    empty_pixel_fraction_sum[category, threshold_index] += (
                        pred_area[negatives].sum() / (HEIGHT * WIDTH)
                    )
    total_positive_count = int(positive_counts.sum())
    total_empty_count = int(empty_counts.sum())
    thresholds = []
    for category in range(len(CLASSES)):
        contributions = tuning_objective(
            positive_dice_sum[category],
            empty_pixel_fraction_sum[category],
            empty_correct[category],
            total_positive_count,
            total_empty_count,
            fp_objective,
        )
        thresholds.append(float(candidates[int(np.argmax(contributions))]))
    return thresholds


@torch.no_grad()
def tune_min_areas(
    model: nn.Module,
    loader: DataLoader,
    thresholds: list[float],
    device: torch.device,
    candidates: list[int],
    tta: bool = False,
    fp_objective: str = "binary",
) -> list[int]:
    """Search candidate component sizes to remove small regions class by class."""
    model.eval()
    positive_dice_sum = np.zeros((len(CLASSES), len(candidates)), dtype=np.float64)
    positive_counts = np.zeros(len(CLASSES), dtype=np.int64)
    empty_correct = np.zeros((len(CLASSES), len(candidates)), dtype=np.int64)
    empty_counts = np.zeros(len(CLASSES), dtype=np.int64)
    empty_pixel_fraction_sum = np.zeros((len(CLASSES), len(candidates)), dtype=np.float64)
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        truth = (targets.to(device, non_blocking=True) >= 0.5).cpu().numpy()
        probabilities = predict_probabilities(model, images, tta=tta).cpu().numpy()
        for category, threshold in enumerate(thresholds):
            true_area = truth[:, category].sum(axis=(1, 2))
            positives, negatives = true_area > 0, true_area == 0
            positive_counts[category] += int(positives.sum())
            empty_counts[category] += int(negatives.sum())
            raw_masks = probabilities[:, category] >= threshold
            for candidate_index, min_area in enumerate(candidates):
                for sample in range(len(images)):
                    predicted = filter_small_components(raw_masks[sample], min_area)
                    predicted_area = int(predicted.sum())
                    if positives[sample]:
                        intersection = int(np.logical_and(predicted, truth[sample, category]).sum())
                        positive_dice_sum[category, candidate_index] += (
                            2.0 * intersection / (predicted_area + int(true_area[sample]))
                        )
                    else:
                        empty_correct[category, candidate_index] += int(predicted_area == 0)
                        empty_pixel_fraction_sum[category, candidate_index] += (
                            predicted_area / (HEIGHT * WIDTH)
                        )
    total_positive_count = int(positive_counts.sum())
    total_empty_count = int(empty_counts.sum())
    min_areas = []
    for category in range(len(CLASSES)):
        contributions = tuning_objective(
            positive_dice_sum[category],
            empty_pixel_fraction_sum[category],
            empty_correct[category],
            total_positive_count,
            total_empty_count,
            fp_objective,
        )
        min_areas.append(int(candidates[int(np.argmax(contributions))]))
    return min_areas


# 6. Imbalance handling and deterministic data loaders
def make_group_sampler(records: pd.DataFrame) -> WeightedRandomSampler:
    """Increase exposure to rare label combinations without changing the dataset size.

    Each image is weighted from its four-bit presence signature. Capping the weight
    limits how often a rare combination is repeated in one sampling epoch.
    """
    signatures = records.apply(presence_signature, axis=1)
    counts = signatures.value_counts()
    clean_count = int(counts.get("0000", 0))
    if clean_count == 0:
        weights = np.ones(len(records), dtype=np.float64)
    else:
        weights = signatures.map(
            lambda signature: min(math.sqrt(clean_count / counts[signature]), 5.0)
        ).to_numpy(dtype=np.float64, copy=True)
    return WeightedRandomSampler(
        weights.tolist(), num_samples=len(records), replacement=True
    )


def make_positive_weights(records: pd.DataFrame, cap: float) -> torch.Tensor:
    """Compute one capped square-root foreground/background weight per class."""
    total_pixels = max(len(records) * HEIGHT * WIDTH, 1)
    weights = []
    for category in CLASSES:
        foreground_pixels = sum(
            int(np.fromstring(encoded, sep=" ", dtype=np.int64)[1::2].sum())
            for encoded in records[category]
            if isinstance(encoded, str) and encoded.strip()
        )
        background_pixels = total_pixels - foreground_pixels
        imbalance = background_pixels / max(foreground_pixels, 1)
        weights.append(min(math.sqrt(imbalance), cap))
    return torch.tensor(weights, dtype=torch.float32)


def make_loaders(
    root: Path,
    batch_size: int,
    workers: int,
    seed: int,
    sampler: str,
    grayscale_input: bool = False,
):
    """Create an image-level 85/15 split and its PyTorch data loaders.

    The split is stratified by the four-class presence signature when each signature
    has enough examples; validation data is not augmented.
    """
    records = image_target_table(root / "train.csv")
    records["presence"] = records.apply(presence_signature, axis=1)
    counts = records["presence"].value_counts()
    # Rare signatures with only one sample cannot be safely split into both sets.
    stratify = records["presence"] if counts.min() >= 2 else None

    from sklearn.model_selection import train_test_split

    train_records, valid_records = train_test_split(
        records, test_size=0.15, random_state=seed, stratify=stratify
    )
    train_dataset = SurfaceDataset(
        root / "train",
        train_records[["image_id", *CLASSES]],
        True,
        grayscale_input=grayscale_input,
    )
    valid_dataset = SurfaceDataset(
        root / "train",
        valid_records[["image_id", *CLASSES]],
        False,
        grayscale_input=grayscale_input,
    )
    weighted_sampler = make_group_sampler(train_records) if sampler == "sqrt" else None
    common_loader_args = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        sampler=weighted_sampler,
        shuffle=weighted_sampler is None,
        drop_last=False,
        **common_loader_args,
    )
    valid_loader = DataLoader(
        valid_dataset,
        shuffle=False,
        **common_loader_args,
    )
    return train_loader, valid_loader, valid_records


def get_split_seed(args: argparse.Namespace) -> int:
    """Use an explicit split seed when supplied, otherwise reuse the training seed."""
    return args.split_seed if args.split_seed is not None else args.seed


# 7. Model training, checkpoint selection, and experiment tracking
def train(args: argparse.Namespace, root: Path, device: torch.device) -> Path:
    """Train one architecture and save its best validation-selected checkpoint.

    The function builds data loaders, applies the imbalance-aware loss, evaluates
    each epoch, restores the best checkpoint, tunes post-processing, and optionally
    logs metrics and the checkpoint to W&B. Returns the checkpoint path.
    """
    seed_everything(args.seed)
    train_loader, valid_loader, _ = make_loaders(
        root,
        args.batch_size,
        args.workers,
        get_split_seed(args),
        args.sampler,
        args.grayscale_input,
    )
    positive_weights = make_positive_weights(
        train_loader.dataset.records, args.positive_weight_cap
    ).to(device)
    print(f"BCE positive weights: {positive_weights.tolist()}")
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    accumulation_steps = max(args.accumulation_steps, 1)
    steps_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    total_steps = max(args.epochs * steps_per_epoch, 1)
    warmup_steps = min(args.warmup_epochs * steps_per_epoch, total_steps)

    # Warm up linearly, then decay the learning rate with a cosine schedule.
    def lr_multiplier(step: int) -> float:
        """Return the learning-rate multiplier for the current optimizer step."""
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    checkpoint_dir = Path(args.output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{args.model}_best.pth"
    best_score, epochs_without_improvement = -1.0, 0
    # The default binary proxy is not the exact pixel-based competition objective.
    selection_key = "binary_fp_score" if args.fp_objective == "binary" else "official_score"
    wandb_run = None
    if args.wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=f"{args.model}-seed{args.seed}" + ("-gray" if args.grayscale_input else ""),
                config=vars(args),
            )
        except ImportError:
            print("W&B is not installed; training continues without tracking.")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        optimizer.zero_grad(set_to_none=True)
        for batch_index, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss = segmentation_loss(
                    model(images),
                    targets,
                    positive_only_dice=args.dice_loss == "positive",
                    positive_weights=positive_weights,
                )
            losses.append(float(loss.detach().item()))
            # Divide each loss by its actual accumulation-group size, including a short final group.
            group_start = (batch_index // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, len(train_loader) - group_start)
            scaler.scale(loss / group_size).backward()
            end_of_group = (batch_index + 1) % accumulation_steps == 0
            end_of_epoch = batch_index + 1 == len(train_loader)
            if end_of_group or end_of_epoch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        metrics = evaluate(model, valid_loader, device)
        learning_rate = optimizer.param_groups[0]["lr"]
        print(
            f"epoch={epoch:02d} loss={np.mean(losses):.4f} "
            f"val_dice={metrics['positive_dice']:.4f} "
            f"val_fp={metrics['false_positive_score']:.4f} "
            f"val_empty_acc={metrics['empty_accuracy']:.4f} "
            f"val_score={metrics['official_score']:.4f} "
            f"val_binary_fp_score={metrics['binary_fp_score']:.4f} "
            f"val_macro_f1={metrics['macro_f1']:.4f} "
            f"lr={learning_rate:.2e}"
        )
        if wandb_run is not None:
            wandb_run.log(
                {"epoch": epoch, "train_loss": np.mean(losses), **metrics, "lr": learning_rate}
            )
        if metrics[selection_key] > best_score:
            # Keep the best epoch's weights, rather than automatically using the last epoch.
            best_score, epochs_without_improvement = metrics[selection_key], 0
            torch.save(
                {
                    "model_name": args.model,
                    "model_state": model.state_dict(),
                    "thresholds": [0.5] * len(CLASSES),
                    "validation_metrics": metrics,
                    "min_areas": [0] * len(CLASSES),
                    "image_height": HEIGHT,
                    "image_width": WIDTH,
                    "training_seed": args.seed,
                    "split_seed": get_split_seed(args),
                    "grayscale_input": args.grayscale_input,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if args.patience and epochs_without_improvement >= args.patience:
                print("Early stopping: validation proxy did not improve.")
                break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    # Calibration reuses validation data, so report its post-processed score as potentially optimistic.
    checkpoint["thresholds"] = tune_thresholds(
        model, valid_loader, device, tta=args.tta, fp_objective=args.fp_objective
    )
    checkpoint["min_areas"] = args.min_area or tune_min_areas(
        model,
        valid_loader,
        checkpoint["thresholds"],
        device,
        args.area_grid,
        tta=args.tta,
        fp_objective=args.fp_objective,
    )
    postprocessed_metrics = evaluate_postprocessed(
        model,
        valid_loader,
        device,
        checkpoint["thresholds"],
        checkpoint["min_areas"],
        tta=args.tta,
    )
    checkpoint["postprocessed_validation_metrics"] = postprocessed_metrics
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved best checkpoint: {checkpoint_path}")
    print(f"Validation-tuned class thresholds: {checkpoint['thresholds']}")
    print(f"Validation-tuned class minimum areas: {checkpoint['min_areas']}")
    print(
        "Post-processed validation score "
        "(same split used for tuning; potentially optimistic): "
        f"{postprocessed_metrics['official_score']:.4f}; "
        f"binary-FP score: {postprocessed_metrics['binary_fp_score']:.4f}"
    )
    if wandb_run is not None:
        wandb_run.log(
            {
                f"threshold_{name}": value
                for name, value in zip(CLASSES, checkpoint["thresholds"])
            }
        )
        wandb_run.log(
            {
                f"min_area_{name}": value
                for name, value in zip(CLASSES, checkpoint["min_areas"])
            }
        )
        wandb_run.log(
            {
                f"postprocessed_validation_{name}": value
                for name, value in postprocessed_metrics.items()
            }
        )
        artifact = wandb.Artifact(
            name=f"{args.model}-checkpoint",
            type="model",
            metadata={
                "seed": args.seed,
                "selection_metric": selection_key,
                "selection_score": best_score,
                "postprocessed_validation_score": postprocessed_metrics["official_score"],
            },
        )
        artifact.add_file(str(checkpoint_path))
        wandb_run.log_artifact(artifact)
        wandb_run.finish()
    return checkpoint_path


# 8. Checkpoint loading and ensemble calibration
def load_models(checkpoints: Iterable[str], device: torch.device):
    """Recreate trained architectures from checkpoints without downloading pretrained weights.

    The checkpoint supplies the learned state and its saved threshold, area, and
    input-mode settings.
    """
    loaded = []
    for checkpoint_path in checkpoints:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model = build_model(checkpoint["model_name"], pretrained=False).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        thresholds = checkpoint.get("thresholds", [0.5] * len(CLASSES))
        min_areas = checkpoint.get("min_areas", [0] * len(CLASSES))
        grayscale_input = checkpoint.get("grayscale_input", False)
        loaded.append((model, thresholds, min_areas, grayscale_input))
    if not loaded:
        raise ValueError("Prediction requires at least one --checkpoint.")
    return loaded


def validate_submission_template(sample: pd.DataFrame) -> None:
    """Check required columns and exactly one row for every image/class combination.

    The sample file remains the source of truth for IDs, row order, and output columns.
    """
    required_columns = {"ID", "image_id", "defect_type", "mask_rle"}
    missing_columns = required_columns.difference(sample.columns)
    if missing_columns:
        raise ValueError(
            "sample_submission.csv is missing required columns: "
            f"{sorted(missing_columns)}"
        )
    pairs = list(zip(sample["image_id"].astype(str), sample["defect_type"].astype(str)))
    expected_pairs = {
        (image_id, defect_type)
        for image_id in sample["image_id"].astype(str).unique()
        for defect_type in CLASSES
    }
    if len(pairs) != len(expected_pairs) or set(pairs) != expected_pairs:
        raise ValueError(
            "sample_submission.csv must contain exactly one row for every "
            "image_id and defect_type combination."
        )


def calibrate_ensemble(
    checkpoints: list[Path], args: argparse.Namespace, root: Path, device: torch.device
) -> Path:
    """Calibrate the mean-probability ensemble on the configured validation split.

    All checkpoints must use the same input mode. The saved JSON records member
    names, split seed, thresholds, component areas, and validation metrics.
    """
    _, valid_loader, _ = make_loaders(
        root,
        args.batch_size,
        args.workers,
        get_split_seed(args),
        args.sampler,
        args.grayscale_input,
    )
    models_and_settings = load_models([str(path) for path in checkpoints], device)
    input_modes = {settings[3] for settings in models_and_settings}
    if input_modes != {args.grayscale_input}:
        raise ValueError("All ensemble checkpoints and calibration must use the same input mode.")
    ensemble = ProbabilityEnsemble(
        [model for model, _, _, _ in models_and_settings]
    ).to(device)
    thresholds = tune_thresholds(
        ensemble, valid_loader, device, tta=args.tta, fp_objective=args.fp_objective
    )
    min_areas = args.min_area or tune_min_areas(
        ensemble,
        valid_loader,
        thresholds,
        device,
        args.area_grid,
        tta=args.tta,
        fp_objective=args.fp_objective,
    )
    metrics = evaluate_postprocessed(
        ensemble, valid_loader, device, thresholds, min_areas, tta=args.tta
    )
    calibration = {
        "model_names": [path.stem.removesuffix("_best") for path in checkpoints],
        "split_seed": get_split_seed(args),
        "thresholds": thresholds,
        "min_areas": min_areas,
        "validation_metrics": metrics,
    }
    calibration_path = Path(args.output_dir) / "ensemble_calibration.json"
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    print(
        "Ensemble validation score after calibration "
        f"(same split used for tuning; potentially optimistic): {metrics['official_score']:.4f}; "
        f"binary-FP score: {metrics['binary_fp_score']:.4f}"
    )
    print(f"Saved ensemble calibration: {calibration_path}")
    if args.wandb:
        try:
            import wandb

            run = wandb.init(
                project=args.wandb_project,
                name=f"ensemble-split{get_split_seed(args)}",
                config={
                    **vars(args),
                    "model": "ensemble",
                    "ensemble_models": calibration["model_names"],
                },
            )
            run.log(
                {
                    f"postprocessed_validation_{name}": value
                    for name, value in metrics.items()
                }
            )
            run.log(
                {
                    f"threshold_{name}": value
                    for name, value in zip(CLASSES, thresholds)
                }
            )
            run.log(
                {
                    f"min_area_{name}": value
                    for name, value in zip(CLASSES, min_areas)
                }
            )
            artifact = wandb.Artifact(
                name=f"ensemble-calibration-seed{args.seed}", type="calibration"
            )
            artifact.add_file(str(calibration_path))
            run.log_artifact(artifact)
            run.finish()
        except ImportError:
            print("W&B is not installed; ensemble calibration was not tracked.")
    return calibration_path


@torch.no_grad()
def predict(args: argparse.Namespace, root: Path, device: torch.device) -> Path:
    """Run inference and write a Kaggle-format CSV using the sample template.

    Multiple checkpoints are probability-averaged. Per-class thresholds and
    connected-component filtering turn probabilities into binary masks, which are
    encoded as column-major RLE. The CSV is saved locally and returned by path.
    """
    output_path = Path(args.output)
    if output_path.suffix.lower() != ".csv":
        raise ValueError(
            "Submission output must be a .csv file matching sample_submission.csv. "
            "Use --checkpoint for the .pth model and --output for the .csv submission."
        )
    sample = pd.read_csv(root / "sample_submission.csv", dtype=str, keep_default_na=False)
    validate_submission_template(sample)
    image_ids = sample["image_id"].drop_duplicates().tolist()
    test_records = pd.DataFrame({"image_id": image_ids})
    dataset = SurfaceDataset(
        root / "test",
        test_records,
        training=False,
        include_masks=False,
        grayscale_input=args.grayscale_input,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    models_and_thresholds = load_models(args.checkpoint, device)
    input_modes = {settings[3] for settings in models_and_thresholds}
    if input_modes != {args.grayscale_input}:
        raise ValueError("Use --grayscale-input exactly when the checkpoint was trained with it.")
    if args.calibration:
        # Reject calibration produced for a different set of ensemble members.
        calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
        expected_models = sorted(
            Path(path).stem.removesuffix("_best") for path in args.checkpoint
        )
        calibrated_models = sorted(calibration.get("model_names", []))
        if expected_models != calibrated_models:
            raise ValueError(
                "The calibration file does not match the supplied checkpoint models."
            )
        thresholds = calibration["thresholds"]
        min_areas = args.min_area or calibration["min_areas"]
        if len(thresholds) != len(CLASSES) or len(min_areas) != len(CLASSES):
            raise ValueError("Calibration must contain one threshold and area per defect class.")
    else:
        thresholds = np.mean([item[1] for item in models_and_thresholds], axis=0)
        min_areas = args.min_area
        if min_areas is None:
            model_min_areas = [item[2] for item in models_and_thresholds]
            min_areas = np.rint(np.mean(model_min_areas, axis=0)).astype(int).tolist()
    encoded_predictions: dict[tuple[str, str], str] = {}
    for images, batch_ids in loader:
        images = images.to(device, non_blocking=True)
        # Accumulate model probabilities for this batch before applying any thresholds.
        ensemble_probability = None
        for model, _, _, _ in models_and_thresholds:
            probabilities = predict_probabilities(model, images, tta=args.tta)
            if ensemble_probability is None:
                ensemble_probability = probabilities
            else:
                ensemble_probability += probabilities
        ensemble_probability = (ensemble_probability / len(models_and_thresholds)).cpu().numpy()
        for image_id, probabilities in zip(batch_ids, ensemble_probability):
            image_id = str(image_id)
            for category, defect_type in enumerate(CLASSES):
                binary = probabilities[category] >= thresholds[category]
                binary = filter_small_components(binary, int(min_areas[category]))
                encoded_predictions[(image_id, defect_type)] = encode_rle(binary) or " "
    # Fill the existing template in its original row order; blank masks use the competition's empty value.
    sample["mask_rle"] = [
        encoded_predictions[(str(row.image_id), row.defect_type)]
        for row in sample.itertuples(index=False)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False)
    print(f"Wrote {len(sample)} predictions in sample_submission.csv format to {output_path}")
    return output_path


# 9. Command-line configuration and program flow
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the public command-line options and validate basic combinations.

    Modes are ``train``, ``predict``, ``train-predict``, and ``calibrate``. Unknown
    notebook kernel arguments are ignored only for the known Jupyter patterns below.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("train", "predict", "train-predict", "calibrate"),
        default="train-predict",
        help="Train and create a submission by default; calibrate combines existing checkpoints.",
    )
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help="Folder containing train.csv, train/, and test/.",
    )
    parser.add_argument(
        "--model",
        choices=(*MODEL_NAMES, "all"),
        default=DEFAULT_MODEL,
        help="Model to train; 'all' trains each model with its own checkpoint and CSV.",
    )
    parser.add_argument("--checkpoint", action="append", default=[], help="Checkpoint; repeat for an ensemble.")
    parser.add_argument(
        "--calibration",
        default=None,
        help="Ensemble thresholds and component areas saved by an all-model training run.",
    )
    parser.add_argument("--output-dir", default="/kaggle/working/checkpoints", help="Directory for model checkpoints and calibration.")
    parser.add_argument("--output", default="/kaggle/working/submission.csv", help="Destination Kaggle-format CSV path.")
    parser.add_argument("--epochs", type=int, default=25, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=12, help="Images per training or inference batch.")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader worker processes.")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW starting learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--warmup-epochs", type=int, default=1, help="Linear learning-rate warmup duration.")
    parser.add_argument("--accumulation-steps", type=int, default=1, help="Microbatches accumulated before an optimizer update.")
    parser.add_argument("--sampler", choices=("sqrt", "uniform"), default="sqrt")
    parser.add_argument("--min-area", nargs=4, type=int, default=None,
                        metavar=("DEFECT_A", "DEFECT_B", "DEFECT_C", "DEFECT_D"),
                        help="Override tuned 8-connected component areas; one value per class.")
    parser.add_argument("--area-grid", nargs="+", type=int,
                        default=[0, 5, 10, 20, 50, 100, 200, 300, 500, 800, 1200],
                        help="Candidate minimum areas swept on validation when --min-area is omitted.")
    parser.add_argument(
        "--fp-objective",
        choices=("binary", "pixel"),
        default="binary",
        help="How tuning and checkpoint selection penalize predictions on empty masks; "
        "'binary' counts any predicted pixel as a full false positive.",
    )
    parser.add_argument(
        "--dice-loss",
        choices=("positive", "all"),
        default="positive",
        help="Compute the Dice loss only on image-class pairs containing a defect, or on all pairs.",
    )
    parser.add_argument(
        "--positive-weight-cap",
        type=float,
        default=10.0,
        help="Maximum square-root foreground-imbalance weight for BCE positive pixels; 1 disables weighting.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=6,
        help="Stop after this many epochs without improvement; 0 trains the full schedule.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for model training and sampling.")
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Validation split seed; defaults to --seed. Keep fixed when comparing model seeds.",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--grayscale-input",
        action="store_true",
        help="Use shared grayscale normalization for images with identical RGB channels; "
        "keep this setting consistent for training, calibration, and prediction.",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        default=bool(os.environ.get("WANDB_API_KEY")),
        help="Track the run; enabled automatically when WANDB_API_KEY is available.",
    )
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", DEFAULT_WANDB_PROJECT),
    )
    parser.add_argument("--no-tta", dest="tta", action="store_false")
    parser.set_defaults(tta=True)
    args, unknown = parser.parse_known_args(argv)
    if args.mode == "calibrate" and not args.checkpoint:
        parser.error("--mode calibrate requires at least one --checkpoint.")
    if args.positive_weight_cap < 1:
        parser.error("--positive-weight-cap must be at least 1.")
    if unknown:
        remaining = []
        index = 0
        while index < len(unknown):
            value = unknown[index]
            if value == "-f" and index + 1 < len(unknown) and Path(unknown[index + 1]).suffix == ".json":
                index += 2
                continue
            if value.startswith("--HistoryManager.hist_file="):
                index += 1
                continue
            remaining.append(value)
            index += 1
        if remaining:
            parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    return args


def main(argv: list[str] | None = None) -> None:
    """Resolve configuration and dispatch the requested end-to-end workflow.

    ``all`` trains the three architectures sequentially, writes one CSV per model,
    calibrates their ensemble, and writes an ensemble CSV in train-predict mode.
    """
    load_kaggle_wandb_secret()
    args = parse_args(argv)
    root = find_data_root(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Data root: {root}; device: {device}")
    if args.mode == "calibrate":
        calibrate_ensemble(
            [Path(path) for path in args.checkpoint], args, root, device
        )
        return
    if args.mode in ("train", "train-predict"):
        # Keep comparisons fair: each model receives the same parsed split and training settings.
        model_names = MODEL_NAMES if args.model == "all" else (args.model,)
        checkpoint_paths = []
        for model_name in model_names:
            run_args = argparse.Namespace(**vars(args))
            run_args.model = model_name
            if args.model == "all":
                run_args.output_dir = str(Path(args.output_dir) / "all_models")
                output = Path(args.output)
                run_args.output = str(
                    output.with_name(f"{output.stem}_{model_name}{output.suffix}")
                )
            checkpoint_path = train(run_args, root, device)
            checkpoint_paths.append(checkpoint_path)
            if args.mode == "train-predict":
                run_args.checkpoint = [str(checkpoint_path)]
                predict(run_args, root, device)
            else:
                print(
                    "Training produced a model checkpoint, not a Kaggle submission. "
                    "Run again with --mode predict --checkpoint "
                    f"{checkpoint_path} --output /kaggle/working/submission.csv, "
                    "then submit the CSV file."
                )
        calibration_path = None
        if args.model == "all":
            calibration_path = calibrate_ensemble(checkpoint_paths, args, root, device)
        if args.mode == "train-predict" and args.model == "all":
            # Use calibration fitted to the exact checkpoints created above.
            ensemble_args = argparse.Namespace(**vars(args))
            ensemble_args.checkpoint = [str(path) for path in checkpoint_paths]
            ensemble_args.calibration = str(calibration_path)
            ensemble_output = Path(args.output)
            ensemble_args.output = str(
                ensemble_output.with_name(
                    f"{ensemble_output.stem}_ensemble{ensemble_output.suffix}"
                )
            )
            predict(ensemble_args, root, device)
    else:
        predict(args, root, device)


if __name__ == "__main__":
    main()