# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

**Input:** an industrial surface image.  
**Output:** one pixel-level mask for each of four defect classes, encoded in the Kaggle competition's column-major run-length format.

This repository contains the full project workflow: data preparation, model training and validation, Kaggle submission generation, local single-image inference, and a Streamlit demonstration app.

> The app runs local checkpoints created by this project. The repository does not include competition images, trained weights, or a hosted deployment.

## At a glance

- **Task:** multilabel semantic segmentation on 800 × 128 industrial images.
- **Classes:** `defect_a`, `defect_b`, `defect_c`, `defect_d`.
- **Dataset:** 11,393 labeled training images and 3,000 unlabeled test images.
- **Models compared:** custom U-Net, U-Net with a ResNet-18 encoder, and DeepLabV3 with a ResNet-50 backbone.
- **Framework:** PyTorch; optional W&B experiment tracking; Streamlit local demo.
- **Submission:** one row per image/class pair with `mask_rle` in the provided template order.

## Project workflow

1. Download the Kaggle files into `public/`.
2. Decode each class's RLE label into a binary mask on the 128 × 800 canvas.
3. Split by image, train with augmentation and imbalance handling, and select checkpoints on held-out validation data.
4. Calibrate per-class thresholds and minimum component areas.
5. Predict test masks, optionally use flip test-time augmentation or ensemble checkpoints, then encode masks back to RLE.
6. Use the Streamlit app for local single-image predictions from a trusted checkpoint.

```mermaid
flowchart LR
    A["Kaggle images + RLE"] --> B["Decode four masks"]
    B --> C["Image-level split + augmentation"]
    C --> D["Train segmentation model"]
    D --> E["Validation + threshold calibration"]
    E --> F["Checkpoint(s)"]
    F --> G["Test inference + flip TTA"]
    G --> H["Threshold + component filter"]
    H --> I["Column-major RLE submission"]
    F --> J["Local Streamlit single-image demo"]
```

### Data and label balance

The training CSV has 45,572 image/class rows: four class rows for each of 11,393 images. There are 38,371 empty masks. Positive image counts are:

| Class | Positive training images | Share |
|---|---:|---:|
| defect_a | 1,081 | 9.5% |
| defect_b | 313 | 2.7% |
| defect_c | 4,100 | 36.0% |
| defect_d | 1,707 | 15.0% |

These are image-level counts, not pixel prevalence. `defect_b` is particularly rare. Training uses square-root sampling over class-presence combinations, capped positive-pixel weights in BCE, and Dice loss on positive image/class pairs.

### Preprocessing

Images are resized to 800 × 128 if needed, converted to RGB and normalized using ImageNet channel statistics. An optional grayscale mode is recorded in checkpoints and must be used consistently at prediction time. Training augmentation applies paired horizontal/vertical flips and modest brightness/offset changes; validation images are not augmented.

Masks are decoded and encoded in column-major order, as required by the competition. Inference thresholds each class independently and can remove small 8-connected components. The project uses four-way flip TTA (identity, horizontal, vertical, and both flips) by default in the Kaggle inference pipeline.

## Model architectures

| Model | Encoder / design | Role |
|---|---|---|
| `unet_scratch` | Four-level convolutional U-Net with a 512-channel bottleneck and skip connections | Custom model trained from scratch |
| `unet_resnet18` | ResNet-18 feature encoder with a U-Net-style decoder | Pretrained-encoder comparison |
| `deeplab_resnet50` | DeepLabV3 with ResNet-50 backbone and atrous spatial pyramid pooling | Stronger multiscale context model |
| `unetpp_efficientnet_b0` | U-Net++ with EfficientNet-B0 encoder | Optional experiment; requires `segmentation-models-pytorch` |

The primary three-model comparison satisfies the vision task. Transformer/tokenizer and NLP RNN requirements sometimes present in generic report templates do not apply to this image-segmentation dataset and were not implemented.

The scratch U-Net uses a contracting encoder, a 512-channel bottleneck, and a symmetric decoder. Each encoder/decoder block applies two 3 × 3 convolution, batch-normalization, and ReLU layers; skip connections concatenate encoder features during upsampling.

```mermaid
flowchart TD
    I["Input 3 × 128 × 800"] --> E1["Encoder 32"]
    E1 --> P1["Pool"]
    P1 --> E2["Encoder 64"]
    E2 --> P2["Pool"]
    P2 --> E3["Encoder 128"]
    E3 --> P3["Pool"]
    P3 --> E4["Encoder 256"]
    E4 --> P4["Pool"]
    P4 --> B["Bottleneck 512"]
    B --> D4["Upsample + skip 256"]
    E4 -. skip .-> D4
    D4 --> D3["Upsample + skip 128"]
    E3 -. skip .-> D3
    D3 --> D2["Upsample + skip 64"]
    E2 -. skip .-> D2
    D2 --> D1["Upsample + skip 32"]
    E1 -. skip .-> D1
    D1 --> O["1 × 1 convolution: 4 class logits"]
```

## Training configuration

The recorded W&B comparisons use seed 42, batch size 12, 25 epochs maximum, AdamW (`lr=3e-4`, `weight_decay=1e-4`), positive-only Dice, a capped positive-pixel weight of 10, square-root sampling, and early-stopping patience 6. The code uses one warmup epoch followed by step-based cosine decay, BCE + Dice loss, gradient clipping, and mixed precision on CUDA. Pretrained encoders request ImageNet weights; a run should only be described as pretrained if its logs confirm that those weights loaded.

To train one model and create a Kaggle submission:

```powershell
python Notebooks/kaggle_solution.py --mode train-predict --data-root public --model deeplab_resnet50 --seed 42 --split-seed 42 --output-dir checkpoints/deeplab_seed42 --output submission_deeplab.csv
```

Train the other required comparison models by substituting `unet_scratch` or `unet_resnet18` for `deeplab_resnet50`. For the complete set of options:

```powershell
python Notebooks/kaggle_solution.py --help
```

`--mode train` saves checkpoints without generating test predictions. `--mode predict` uses existing checkpoints, and `--mode calibrate` tunes an ensemble from existing checkpoints. The default `--model all` includes the optional U-Net++ model as well as the three primary models.

### Optional W&B tracking

Set `WANDB_API_KEY` in the environment or configure the key in Kaggle Secrets; never put the key in source control. Add `--wandb` and optionally `--wandb-project <project-name>` to training commands. Check W&B itself to verify runs were recorded.

## Validation results

The competition score is `0.70 × positive-pair Dice + 0.20 × false-positive score + 0.10 × empty-prediction accuracy`. The code also reports image-level per-class F1 and macro-F1. The table shows the latest matched seed-42 25-epoch W&B summaries available in the project files:

| Model | Post-processed validation score | Validation macro-F1 |
|---|---:|---:|
| U-Net, scratch | 0.7061 | 0.5953 |
| U-Net, ResNet-18 | 0.7171 | 0.6511 |
| DeepLabV3, ResNet-50 | **0.7432** | **0.7152** |

The validation thresholds and component areas were tuned on that split, so post-processed validation results may be optimistic. The W&B export contains run summaries, not epoch-by-epoch history; loss curves are not included here.

### Kaggle leaderboard status

Local notes mention 0.69540, 0.69660, and 0.65871 for different submissions but do not include enough submission metadata to reconcile them. Therefore, the final Kaggle score and rank are **unverified**. Do not report the validation scores above as leaderboard results.

## Local Streamlit app

Install dependencies, place a trusted trained `.pth` checkpoint on disk, then run:

```powershell
streamlit run app.py
```

In the sidebar, enter one checkpoint path per line. Multiple checkpoints are averaged; for an ensemble, optionally supply the matching `ensemble_calibration.json`. Upload a JPG, PNG, BMP, TIFF, or WEBP image and select **Analyze image**. The app displays the predicted overlay and per-class pixel summary, and provides RLE CSV and ZIP downloads. The single-image CSV has `image_id`, `defect_type`, and `mask_rle` columns; use the batch CLI for the full Kaggle template, including `ID`. The app keeps the upload in process memory and does not save it to disk.

You can set initial paths using `SURFACEGUARD_CHECKPOINTS` and `SURFACEGUARD_CALIBRATION`. Only load checkpoints you trust: PyTorch checkpoint files are executable serialization formats. The app does not download weights from an external model hub.

## Kaggle batch prediction

For batch Kaggle predictions, use the training script rather than the single-image app:

```powershell
python Notebooks/kaggle_solution.py --mode predict --data-root public --checkpoint checkpoints/deeplab_seed42/deeplab_resnet50_best.pth --output submission.csv
```

The prediction command uses `sample_submission.csv` as the definitive schema and row-order template. For an ensemble, repeat `--checkpoint` for each model and pass the calibration file generated for those exact checkpoints with `--calibration`.

## Setup

Use Python 3.10+ and a compatible PyTorch installation. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`. CUDA is recommended for training. The Streamlit UI can run locally on CPU, but model inference may be slower.

## Tests

The postprocessing tests cover RLE round-tripping, empty masks, malformed RLE, and connected-component area filtering:

```powershell
python -m unittest discover -s tests -v
```

The CLI can also be smoke-tested without training:

```powershell
python Notebooks/kaggle_solution.py --help
```

## Repository layout

```text
surfaceguard-industrial-surface-anomaly-segmentation/
├── app.py                         # Streamlit single-image demo
├── inference.py                   # Checkpoint loading and model prediction
├── postprocess.py                 # Input checks, mask rules, RLE, overlays
├── Notebooks/
│   ├── kaggle_solution.py         # Main training and batch submission pipeline
│   └── kaggle_solution_best_candidate.py
├── Milestones/                    # Course milestone notebooks
├── models/README.md               # Checkpoint storage guidance
├── public/README.md               # Local competition-data layout
├── reports/                       # Markdown/DOCX report
├── tests/test_postprocess.py
├── .streamlit/config.toml
├── requirements.txt
└── .gitignore
```

## Limitations

- The local app needs a checkpoint generated by the project; none is distributed.
- The project has no verified public Kaggle rank, and local score notes conflict.
- Per-epoch W&B history and validation loss curves were not present in the supplied export.
- Calibration on the same validation split can overfit thresholds and component areas.
- Defect B is rare, and a good aggregate score does not guarantee equal performance for all classes.
- The app resizes uploaded images to the training dimensions; results on images unlike the competition's industrial strips may be unreliable.
- This is an academic prototype, not a certified industrial safety or quality-control system.

## References

- U-Net: Ronneberger et al., 2015, https://arxiv.org/abs/1505.04597
- ResNet: He et al., 2016, https://arxiv.org/abs/1512.03385
- DeepLabV3: Chen et al., 2017, https://arxiv.org/abs/1706.05587
- AdamW: Loshchilov and Hutter, 2019, https://arxiv.org/abs/1711.05101
- Kaggle competition: https://www.kaggle.com/competitions/industrial-surface-defect-detection
- PyTorch and torchvision documentation: https://pytorch.org/docs/ and https://pytorch.org/vision/
