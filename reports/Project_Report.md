# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

## Abstract / Executive Summary

This project builds an automated visual-inspection pipeline for locating four types of industrial surface defects at pixel level. The training data contains 11,393 images (800 × 128 pixels) with run-length encoded masks; the test set contains 3,000 unlabelled images. The pipeline decodes annotations into four-channel masks, trains segmentation networks, calibrates class-specific prediction thresholds, and converts predicted masks back to the competition's column-major RLE format.

Three task-appropriate architectures were compared: a U-Net trained from scratch, a U-Net with a ResNet-18 encoder, and DeepLabV3 with a ResNet-50 backbone. In the latest matched seed-42 W&B run set, their post-processed validation competition scores were 0.7061, 0.7171, and 0.7432, respectively. Their image-level macro-F1 scores were 0.5953, 0.6511, and 0.7152. DeepLabV3-ResNet50 was strongest on these validation results, at a higher training cost. Local project notes contain conflicting Kaggle scores and do not identify the exact submitted file or leaderboard rank; those claims are therefore not presented as verified outcomes.

The provided report template includes NLP-specific tokenizer, transformer, and RNN requirements. Those do not fit this image-segmentation competition. This report instead documents the three implemented computer-vision models and explicitly notes the mismatch rather than claiming unimplemented NLP models.

## 1. Introduction

### Problem statement and objectives

The competition asks participants to predict a separate binary segmentation mask for each of four defect categories: `defect_a`, `defect_b`, `defect_c`, and `defect_d`. Images may contain no defects, one category, or multiple categories. The task is therefore multilabel semantic segmentation, not image classification: the output must identify both defect type and pixel location.

The project objectives were to build a reproducible PyTorch data and inference pipeline, compare a scratch-built model with pretrained-encoder alternatives, measure performance using the competition's weighted metric and image-presence F1, and generate a valid Kaggle submission file.

The report covers the dataset and preparation, model designs and training, validation and leaderboard evidence, and limitations and next steps.

### Why the NLP template is adapted

The supplied guidelines request a tokenizer, fine-tuned language model, and RNN. No text is being classified here, and tokenizing image pixels or substituting a text RNN would not solve the stated task. The project implements three segmentation architectures instead: a custom U-Net, a ResNet-18 U-Net, and DeepLabV3-ResNet50. No transformer or RNN experiment is claimed.

## 2. Dataset and preprocessing

### Dataset and exploratory analysis

The local competition data has 11,393 training images, 3,000 test images, and 45,572 annotation rows: one row per training-image/defect-type pair. Each image is 800 × 128 pixels. The RLE field is empty for 38,371 pairs, so the task has a substantial empty-mask and class-imbalance component.

| Defect type | Positive training images | Share of training images |
|---|---:|---:|
| defect_a | 1,081 | 9.5% |
| defect_b | 313 | 2.7% |
| defect_c | 4,100 | 36.0% |
| defect_d | 1,707 | 15.0% |

These are image-level counts, not pixel prevalence. `defect_b` is especially rare, making false alarms on empty image/class pairs and missed positive masks important failure modes. The available local evidence supports these counts and dimensions; it does not include a saved visual EDA report or pixel-area distribution, so no such measurements are asserted here.

### Preparation and augmentation

The CSV is pivoted to one record per image with four RLE labels. RLE is decoded in column-major order into a 128 × 800 binary mask per class, then the four masks are stacked as the target tensor. Images are converted to RGB, resized only if needed, scaled to [0, 1], and normalized with ImageNet channel statistics. A grayscale-normalization option exists as an experiment, but it is not treated as the default result here.

Training-only augmentation applies horizontal and vertical flips, and modest brightness/offset changes. Geometric transforms are applied identically to image and masks. Validation receives no augmentation. A seeded image-level split holds out 15% of the training images, stratifying by the four-class presence signature where possible. Training also uses square-root-weighted sampling of class combinations and capped positive-pixel weights in the BCE loss to mitigate imbalance.

## 3. Input representation

There is no tokenizer: the model input is a normalized image tensor with shape `(batch, 3, 128, 800)`. The model emits four spatial logit maps, one per defect class. Masks and predictions are converted between binary arrays and the competition's column-major RLE convention. For inference, the pipeline can average probabilities from horizontal/vertical flips, threshold each class independently, remove small connected components, and fill the supplied submission template while preserving its row order.

## 4. Models and training

All three compared models solve the same four-channel segmentation task. W&B configuration shows seed 42, 25-epoch maximum, batch size 12, AdamW learning rate 0.0003 and weight decay 0.0001, positive-only Dice loss, positive-weight cap 10, square-root sampling, and early-stopping patience 6. The code uses one warmup epoch followed by step-based cosine decay, BCE plus Dice loss (0.5 each), mixed precision on CUDA, gradient clipping, and checkpoint selection on validation performance. Model parameters are optimized end-to-end; no layers are explicitly frozen. Quantization was not used. The pretrained models request ImageNet encoder weights, but the available export does not independently confirm that the weights downloaded successfully for every run.

### Model 1 — DeepLabV3 with ResNet-50

DeepLabV3 uses a ResNet-50 feature extractor and atrous spatial pyramid pooling to combine context at multiple receptive-field scales before producing per-class segmentation logits. This context aggregation is useful for defects whose size and shape vary. The project uses the torchvision segmentation implementation with four output classes and no auxiliary head. Its ResNet-50 backbone requests ImageNet initialization; the full network is optimized during fine-tuning.

### Model 2 — Custom U-Net trained from scratch

The custom network uses a contracting encoder, a 512-channel bottleneck, and a symmetric expanding decoder. Each block contains two 3 × 3 convolution, batch-normalization, and ReLU layers. Max pooling reduces spatial resolution; bilinear upsampling and skip concatenation recover localization detail. A 1 × 1 convolution produces four output logits.

```mermaid
flowchart TD
    I["Input 3 × 128 × 800"] --> E1["Encoder 32"]
    E1 --> P1["MaxPool"]
    P1 --> E2["Encoder 64"]
    E2 --> P2["MaxPool"]
    P2 --> E3["Encoder 128"]
    E3 --> P3["MaxPool"]
    P3 --> E4["Encoder 256"]
    E4 --> P4["MaxPool"]
    P4 --> B["Bottleneck 512"]
    B --> U4["Upsample + concat skip E4"]
    E4 -. skip .-> U4
    U4 --> D4["Decoder 256"]
    D4 --> U3["Upsample + concat skip E3"]
    E3 -. skip .-> U3
    U3 --> D3["Decoder 128"]
    D3 --> U2["Upsample + concat skip E2"]
    E2 -. skip .-> U2
    U2 --> D2["Decoder 64"]
    D2 --> U1["Upsample + concat skip E1"]
    E1 -. skip .-> U1
    U1 --> D1["Decoder 32"]
    D1 --> O["1 × 1 conv: 4 defect logits"]
```

Skip connections preserve fine image structure that can be lost during downsampling. Training from scratch provides the required custom deep-learning baseline and allows comparison against transferred visual features.

### Model 3 — U-Net with ResNet-18 encoder

This model replaces the custom encoder with ResNet-18 feature stages and uses a convolutional decoder with skip connections to return to the original mask resolution. It retains U-Net's spatial recovery while using a lighter pretrained backbone than ResNet-50. As with DeepLabV3, ImageNet weights are requested and the model is fine-tuned end-to-end.

### Architecture trade-offs

The scratch U-Net is custom and avoids dependence on pretrained weights, but it must learn visual features from this dataset alone. ResNet-18 U-Net adds transfer learning with a comparatively compact encoder. DeepLabV3-ResNet50 provides stronger multiscale context and led the available validation comparison, but took substantially longer in the logged runs. The benchmark is vision-specific; Transformer/RNN comparisons are not applicable evidence for this task.

## 5. Evaluation and comparative results

### Metrics

The competition score is the weighted combination:

`0.70 × positive-pair Dice + 0.20 × false-positive score + 0.10 × empty-prediction accuracy`

Positive-pair Dice measures overlap only where the ground-truth class mask is nonempty. The false-positive component penalizes predicted pixels on empty image/class pairs; empty-prediction accuracy measures the fraction of those pairs predicted completely empty. The project also reports macro-F1 for image-level class presence, which complements pixel overlap but is not the competition's primary metric.

### W&B comparison

The table uses the latest complete matched seed-42, 25-epoch model runs in the supplied W&B export. “Post-processed validation score” includes thresholds and component-area filtering calibrated on that validation split, so it may be optimistic. Runtime is the W&B run duration in seconds, not a hardware-independent speed benchmark.

| Model | Train loss (final logged) | Post-processed validation score | Validation macro-F1 | Logged runtime |
|---|---:|---:|---:|---:|
| U-Net, scratch | 0.1737 | 0.7061 | 0.5953 | 5,582 s |
| U-Net, ResNet-18 | 0.1436 | 0.7171 | 0.6511 | 2,805 s |
| DeepLabV3, ResNet-50 | 0.0772 | **0.7432** | **0.7152** | 9,873 s |

The validation-score comparison is also shown below:

```text
Scratch U-Net     0.7061  ############################
ResNet-18 U-Net   0.7171  #############################
DeepLabV3-R50     0.7432  ##############################
```

The bar lengths are a simple visualization of the exported final validation summaries, not epoch-by-epoch learning curves. The supplied W&B CSV contains run summaries rather than per-epoch histories, so it does not support honest training/validation loss curves or metric-progression plots. It also does not provide validation loss values for these runs. Those plots should be added from W&B history exports if the underlying run histories remain available.

DeepLabV3-ResNet50 leads on both reported validation metrics, while U-Net-ResNet18 is faster in these logged runs. The scratch U-Net has the lowest macro-F1, but its positive-pair Dice is close to the ResNet-18 U-Net's value in the selected run; overall score also rewards avoiding false positives. More than one W&B run exists per model, and the five completed runs with the matching configuration average 0.7430/0.7234 (DeepLab), 0.7144/0.6475 (ResNet-18 U-Net), and 0.7065/0.5991 (scratch U-Net) for post-processed score/macro-F1. Small differences from run to run reinforce the need to retain seeds, code versions, and complete histories.

### Kaggle result and rank

Kaggle score attribution is unresolved in the local project records. The README mentions 0.69540 and 0.65871 in separate contexts; the viva walkthrough mentions a recorded 0.69660 personal best but cautions that its model and CSV are unidentified. No local leaderboard screenshot/export or rank was found to reconcile these values. Accordingly, **0.69660 is an unverified reported personal-best score, not a verified score for the model selected above; leaderboard rank is unavailable**. The validation score must not be presented as a Kaggle leaderboard score.

## 6. Conclusion and future work

The project demonstrates a complete segmentation workflow: RLE decoding and encoding, image-level validation, imbalance-aware training, three distinct model families, probability calibration, and submission-template validation. On the available matched W&B evidence, DeepLabV3-ResNet50 is the strongest candidate, although its longer runtime and the validation-tuning bias should be considered. Class imbalance is substantial—especially for `defect_b`—and segmentation quality should be considered alongside empty-mask false alarms.

The most important evidence gaps are the unverified pretrained-weight loading status, absent per-epoch W&B histories, and contradictory leaderboard-score notes. Future work should (1) export and archive full W&B histories and the exact code/config for each run; (2) record the Kaggle submission ID, score, and rank beside each generated CSV; (3) evaluate with an untouched validation set or nested calibration to reduce threshold overfitting; (4) report per-class Dice and false-alarm examples, especially for `defect_b`; and (5) compare ensembles or grayscale preprocessing under the same split and compute budget before claiming an improvement.

## References

1. Ronneberger, O., Fischer, P., and Brox, T. “U-Net: Convolutional Networks for Biomedical Image Segmentation.” MICCAI, 2015. https://arxiv.org/abs/1505.04597
2. He, K., Zhang, X., Ren, S., and Sun, J. “Deep Residual Learning for Image Recognition.” CVPR, 2016. https://arxiv.org/abs/1512.03385
3. Chen, L.-C. et al. “Rethinking Atrous Convolution for Semantic Image Segmentation.” arXiv, 2017. https://arxiv.org/abs/1706.05587
4. Loshchilov, I. and Hutter, F. “Decoupled Weight Decay Regularization.” ICLR, 2019. https://arxiv.org/abs/1711.05101
5. PyTorch documentation, “Torchvision Models” and “Semantic Segmentation.” https://pytorch.org/vision/stable/models.html and https://pytorch.org/vision/stable/models/segmentation.html
6. Kaggle competition materials: “SurfaceGuard AI: Industrial Surface Anomaly Segmentation,” local project dataset and submission specification.
7. Weights & Biases run-summary export supplied with the working project (used to calculate the reported run summaries; excluded from this repository because it contains run metadata).
8. Project implementation and setup documentation: [`Notebooks/kaggle_solution.py`](../Notebooks/kaggle_solution.py) and [`README.md`](../README.md).
