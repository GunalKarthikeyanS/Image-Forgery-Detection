# Image Forgery Detection and Localization

Detection and pixel-level localization of **copy-move forgeries in biomedical research images**, comparing U-Net variants, a pretrained Swin-UNet and Error Level Analysis (ELA) inputs on the [Recod.ai/LUC Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection) dataset.

Each model outputs a mask marking where an image was manipulated; the same output decides whether the whole image is authentic or forged.

## Results

Test set: 1,025 images (550 forged, 475 authentic). Dice and IoU are measured on forged images; accuracy, F1 and ROC-AUC on all images.

| Experiment | Dice | IoU | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|---|
| U-Net, BCE loss | 0.072 | 0.049 | 0.527 | 0.248 | 0.562 |
| U-Net, BCE + Dice + IoU | 0.367 | 0.262 | 0.568 | 0.697 | 0.635 |
| U-Net, deep supervision | 0.382 | 0.275 | 0.578 | 0.695 | 0.636 |
| **U-Net + ELA input** | **0.387** | **0.276** | **0.579** | 0.691 | **0.662** |
| Swin-UNet (pretrained) | 0.297 | 0.204 | 0.527 | 0.667 | 0.532 |

Per-experiment test scores and per-epoch training logs are in [`results/`](results/).

![Example predictions from the best model (U-Net + ELA): image, true mask, predicted mask](results/predictions.png)

*Example test images from the best model (U-Net + ELA): three forged, then two authentic. Columns: image, true mask, predicted mask.*

**Findings**

- **The loss function mattered most.** With plain BCE the model learned to predict almost no forged pixels (test Dice 0.07), because forged regions cover a tiny fraction of each image. Adding Dice and IoU terms raised Dice about 5× to 0.37.
- **ELA gave a small improvement** in both localization (Dice 0.367 → 0.387) and detection (ROC-AUC 0.635 → 0.662), even though the images are PNG. With one run per setup, part of this gain may be run-to-run variation.
- **Deep supervision helped localization slightly** (Dice 0.382) and did not change detection.
- **The pretrained Swin-UNet underperformed the U-Net** (Dice 0.297). Possible reasons: ImageNet pretraining on natural photos rather than microscopy, coarser finest features (stride 4), and a learning rate likely too high for fine-tuning a pretrained transformer.
- **Image-level detection remains weak** (best ROC-AUC 0.66, accuracy 0.58). The models learn to outline cell-like regions but not to recognize that a region was *copied* from elsewhere in the image, which requires comparing regions with each other. F1 around 0.69 reflects the models labelling most images as forged.

## Dataset

[Recod.ai/LUC Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection) (Kaggle): microscopy and other biomedical images in which regions were duplicated within the same image.

- 2,377 authentic and 2,751 forged training images (PNG), each forged image with a `.npy` mask
- Authentic and forged images share file names (a forged image is an edited copy of the authentic one), so images with the same name are always kept in the same split
- Split: 70% train, 10% validation, 20% test, each with both authentic and forged images

## Models

| Model | Parameters | Description |
|---|---|---|
| U-Net | 16.5M | Residual convolution blocks with instance normalization and PReLU, bilinear down- and up-sampling, additive skip connections |
| U-Net, deep supervision | 16.5M | Five output heads (one per decoder level), all trained; predictions from the finest head |
| Swin-UNet | 31.6M | ImageNet-pretrained Swin-Tiny encoder (via `timm`) with a convolutional U-Net decoder and concatenated skips |

**ELA (Error Level Analysis):** each image is re-saved as JPEG at quality 90 and the amplified difference is added as three extra input channels.

**Training:** 448×448 inputs, 15 epochs, AdamW (learning rate 5e-4, weight decay 1e-4), cosine decay, mixed precision, JPEG-compression, colour-jitter and flip augmentation; the checkpoint with the best validation Dice is kept.

A Swin-UNet with ELA input was also attempted but produced NaN outputs under mixed precision; since the U-Net runs already answer the ELA question, it was dropped.

## Fixes compared with the original code

The original notebooks (in [`legacy/`](legacy/)) reported only Dice/IoU on forged images. Corrected here:

- **Masks matched by order, not name.** Forged images and masks were paired by `os.listdir` order, which is arbitrary; they are now matched by file name.
- **Forged-only test set.** The image list was ordered authentic-then-forged and split by position, so the test set contained no authentic images.
- **Leakage between paired images.** An authentic image and its forged copy could land in different splits; they now always share a split.
- **Augmented, shuffled test data.** Evaluation is now deterministic.
- **Deep supervision trained one head.** All five heads are now trained.
- **Blurred masks.** Masks are resized with nearest-neighbour instead of bicubic interpolation.
- **No detection metrics.** Accuracy, F1 and ROC-AUC are now reported.

The original notebooks also tried CAT-Net and MicroSegNet, both medical-imaging models (prostate MRI and micro-ultrasound; this CAT-Net is unrelated to the forgery-detection model of the same name) trained from scratch; they are replaced here by a pretrained Swin-UNet.

## Repository

```
├── src/
│   ├── dataset.py      data splits, image–mask matching, ELA, augmentation
│   ├── models.py       U-Net, U-Net with deep supervision, Swin-UNet
│   ├── losses.py       BCE + Dice + IoU, deep supervision loss
│   ├── metrics.py      Dice, IoU, accuracy, F1, ROC-AUC
│   └── train.py        training loop
├── notebooks/
│   └── train_and_evaluate.ipynb   runs all experiments on Google Colab
├── results/            test scores, training logs and example predictions
└── legacy/             original notebooks and code, unchanged
```

## How to run

1. Accept the competition rules on Kaggle and create an API token (Kaggle → Settings → API Tokens).
2. Open `notebooks/train_and_evaluate.ipynb` in Google Colab with a T4 GPU runtime.
3. Run the cells in order. The notebook downloads the dataset with your token (typed into a hidden prompt, never saved) and stores checkpoints and results on Google Drive, so finished experiments are skipped after a disconnect.

Each experiment takes about 1.5 hours on a T4.

## Limitations

- One training run and one random split per setup, so small differences between experiments may not be significant.
- Images are padded to 448×448, which shrinks large images and can hide small forged regions.
- Detection uses the segmentation output with a fixed threshold of 0.5.
- Standard segmentation models do not compare regions within an image, which copy-move detection needs; a self-correlation or region-matching component is the natural next step.

## Credits

Team project by **Gunal Karthikeyan Saravanan** and **Hyeonwook Kim**.

- Original model code and training notebooks (in `legacy/`): Hyeonwook Kim
- Corrected data pipeline, evaluation, ELA, Swin-UNet and experiments (`src/`, `notebooks/`, `results/`): Gunal Karthikeyan Saravanan
