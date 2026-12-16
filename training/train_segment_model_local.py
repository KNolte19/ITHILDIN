# SPDX-FileCopyrightText: 2026 Kristopher Nolte
# SPDX-License-Identifier: AGPL-3.0-only

"""
ITHILDIN Segmentation Model Training Script (Local Version)

This script trains a wing vein segmentation model using a UNet++ architecture with an
ImageNet-pretrained EfficientNet-b0 encoder adapted to grayscale input.
It's designed to run locally with direct access to the training data in the repository.
Hyperparameters, per-epoch metrics, previews and the trained weights are tracked with
Weights & Biases (see WANDB_MODE).

The trained model is a frozen input to the landmark pipeline: its vein probability
map is the segmentation channel of the landmark model (train_landmark_model_local.py).

Author: Kristopher Nolte
"""

import os
import json
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
import skimage as ski
from sklearn.model_selection import KFold
import torchvision.transforms.functional as TF
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader
from skimage.morphology import skeletonize, dilation, diamond
from skimage.measure import label
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import hashlib
import wandb

# ============================================================================
# ENVIRONMENT & DATA LOCATION
# THIS IS THE ONLY SECTION THAT DIFFERS BETWEEN THE LOCAL AND COLAB VERSION
# ============================================================================

EXPERIMENT = "example"  # Experiment name (should match data directory)
DATA_PATH = "./training/{}/".format(EXPERIMENT)  # Path to training data directory (relative to repo root)
OUTPUT_DIR = "./training/{}/".format(EXPERIMENT)  # Directory to save trained models
NUM_WORKERS = 0  # DataLoader workers (0 is safest on macOS/MPS).

# ============================================================================
# CONFIGURATION PARAMETERS - Modify these for your experiment
# ============================================================================

# Training Hyperparameters
LEARNING_RATE = 1e-5  # Initial learning rate
EPOCHS = 32  # Number of training epochs
BATCH_SIZE = 8  # Batch size for training
IMAGE_HEIGHT, IMAGE_WIDTH = 320, 640  # Segmentation input size
                                     

# Image Processing Settings
CONTRAST = None # Deprecated, kept for compatibility with older scripts, all models use None

# Augmentation (identical to the landmark script)
HFLIP = True  # Mirror wings at random (the data contains left and right wings)

# Loss Function Parameters: BCE_WEIGHT * BCE + DICE_WEIGHT * Dice + SKELETON_WEIGHT * SkelRecall
# BCE + Dice with equal weights is the nnU-Net default; Skeleton Recall (Kirchhoff et al.
# 2024, Eq. 2) is added on top. Recall alone favours over-segmentation (thick veins); lower
# SKELETON_WEIGHT if predicted veins become too wide, raise it if thin veins break up.
BCE_WEIGHT = 1.0
DICE_WEIGHT = 1.0
SKELETON_WEIGHT = 1.0
SKELETON_TUBE_RADIUS = 2  # Diamond radius of the tubed skeleton (Kirchhoff et al. 2024, Alg. 1)

# Learning Rate Scheduler Parameters
WARMUP_EPOCHS = 12  # Number of warmup epochs
WARMUP_FACTOR = 0.01  # Starting learning rate multiplier for warmup

# Cross-Validation Settings
K_FOLDS = 5  # Number of folds for cross-validation
FOLD = 0  # Which fold to train on (0 to K_FOLDS-1)

# Transfer Learning Settings
RETRAIN = True  # True: warm-start the full model from RETRAIN_WEIGHTS.
                # False: train from the ImageNet-pretrained encoder only.
RETRAIN_WEIGHTS = "training/data_combined/segmentation_weights_fold-0.pth"

# Visualization Settings
SHOW_PREVIEW = True  # Set to True to display training data preview
SAVE_PREVIEW = False  # Set to True to save preview images

# Experiment Tracking (Weights & Biases)
# "online": log to wandb.ai (run `wandb login` once); "offline": log to ./wandb and upload
# later with `wandb sync`; "disabled": no tracking.
WANDB_MODE = "disabled"
WANDB_PROJECT = "ITHILDIN"
WANDB_ENTITY = None     # W&B team or user name (None: your default entity)
WANDB_LOG_MODEL = True  # Upload the trained weights as a versioned W&B model artifact

DEVICE = None  # Device to use for training (auto-detect if None)

# ============================================================================
# SETUP
# ============================================================================

# Seed RNGs for reproducibility (KFold uses its own random_state=42 below)
torch.manual_seed(42)
np.random.seed(42)

# Auto-detect device if not specified
if DEVICE is None:
    DEVICE = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

print(f"Using {DEVICE} device")

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"\n{'='*60}")
print(f"ITHILDIN SEGMENTATION MODEL TRAINING")
print(f"{'='*60}")
print(f"Experiment: {EXPERIMENT}")
print(f"Data Path: {DATA_PATH}")
print(f"Image Size: {IMAGE_HEIGHT}x{IMAGE_WIDTH}")
print(f"Contrast: {CONTRAST}")
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")
print(f"Learning Rate: {LEARNING_RATE}")
print(f"Fold: {FOLD} (of {K_FOLDS} folds, 0-indexed)")
print(f"Loss: {BCE_WEIGHT} * BCE + {DICE_WEIGHT} * Dice + {SKELETON_WEIGHT} * SkelRecall")
print(f"Retrain from existing weights: {RETRAIN}")
print(f"Output Directory: {OUTPUT_DIR}")
print(f"{'='*60}\n")

# ============================================================================
# EXPERIMENT TRACKING
# ============================================================================

# Every upper-case setting above is a hyperparameter of this run and is logged as its config
config = {k: v for k, v in globals().items()
          if k.isupper() and not k.startswith("WANDB") and isinstance(v, (bool, int, float, str, type(None)))}

run = wandb.init(
    project=WANDB_PROJECT, entity=WANDB_ENTITY, mode=WANDB_MODE, config=config,
    job_type="segmentation", group=f"{EXPERIMENT}_segmentation", name=f"{EXPERIMENT}_segmentation_fold{FOLD}",
)

# Per-epoch metrics are plotted against the epoch; the run summary keeps the best test values
wandb.define_metric("epoch")
wandb.define_metric("train/*", step_metric="epoch")
wandb.define_metric("test/*", step_metric="epoch")
wandb.define_metric("test/dice", step_metric="epoch", summary="max")
wandb.define_metric("test/cldice", step_metric="epoch", summary="max")
wandb.define_metric("test/skel_recall", step_metric="epoch", summary="max")
wandb.define_metric("test/component_error", step_metric="epoch", summary="min")

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading training data...")

# Construct data paths
data_prefix = os.path.join(DATA_PATH, f"forsegment_{EXPERIMENT}")
file_list = np.load(f"{data_prefix}_images.npy")
segment_list = np.load(f"{data_prefix}_segments.npy")
path_list = np.load(f"{data_prefix}_paths.npy")

# Scale images to [0, 1] whether they are stored as 0-255 or 0-1, and binarize the masks
# whether they are stored as 0/1 or 0/255. Arrays are loaded once and kept compact.
IMAGE_SCALE = 255.0 if file_list.max() > 1 else 1.0
segment_list = segment_list > segment_list.max() / 2

print(f"Loaded {len(file_list)} images")
print(f"Image shape: {file_list.shape} (scaled by 1/{IMAGE_SCALE:.0f})")
print(f"Segment shape: {segment_list.shape}")

# ============================================================================
# SPLIT DATA INTO FOLDS
# ============================================================================

print(f"\nSplitting data into {K_FOLDS} folds...")

kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
train_idx, test_idx = list(kf.split(np.arange(len(file_list))))[FOLD]

train_file_list, test_file_list = file_list[train_idx], file_list[test_idx]
train_segment_list, test_segment_list = segment_list[train_idx], segment_list[test_idx]
train_path_list, test_path_list = path_list[train_idx], path_list[test_idx]
del file_list, segment_list  # keep a single copy of the data in memory

print(f"Training samples: {len(train_file_list)}")
print(f"Testing samples: {len(test_file_list)}")
wandb.config.update({"n_train": len(train_idx), "n_test": len(test_idx)})

# ============================================================================
# SEGMENTATION TARGETS
# ============================================================================

def resize_mask(mask, size=(IMAGE_HEIGHT, IMAGE_WIDTH)):
    """
    Resize a binary vein mask (1, H, W) without losing thin veins.

    Downsampling uses adaptive max pooling: a target pixel is vein if any source
    pixel it covers is vein. Bilinear resizing followed by a 0.5 threshold erases
    veins of 1 px (at 2x) and thins those of 2 px. The price is a slight widening,
    at most one target pixel. Upsampling uses nearest neighbour.
    """
    if mask.shape[-2] >= size[0] and mask.shape[-1] >= size[1]:
        return F.adaptive_max_pool2d(mask, size)
    return F.interpolate(mask[None], size=size, mode="nearest")[0]


def tubed_skeleton(mask, radius=SKELETON_TUBE_RADIUS):
    """
    Tubed skeleton of a binary ground truth mask (Kirchhoff et al. 2024, Alg. 1):
    skeletonize, dilate with a diamond kernel to make the skeleton tubular, and
    intersect with the mask so the tube never leaves the vein.

    Args:
        mask: (1, H, W) binary float tensor.

    Returns:
        (1, H, W) float32 tensor with 1.0 on the tubed skeleton.
    """
    binary = mask[0].numpy() > 0.5
    tubed = dilation(skeletonize(binary), diamond(radius)) & binary
    return torch.from_numpy(tubed.astype(np.float32)).unsqueeze(0)

# ============================================================================
# DATASET CLASS
# ============================================================================

class CustomDataset(Dataset):
    """
    Custom Dataset for vein segmentation training.

    Expected inputs:
    - file_image: array-like of shape (N, H, W, C) with values in [0, IMAGE_SCALE]
    - file_segment: boolean array-like of shape (N, H, W) with the vein mask
    - file_path: array-like of shape (N,) with image paths
    - augment_transforms: torchvision transforms for augmentation
    - augment_bool: whether to apply augmentations

    Returns (image (1, IMAGE_HEIGHT, IMAGE_WIDTH), mask (1, H, W), tubed skeleton
    (1, H, W), path). The tubed skeleton is derived from the mask after augmentation.
    """
    def __init__(self, file_image, file_segment, file_path, augment_transforms, augment_bool=False):
        self.input_img = file_image
        self.segment = file_segment
        self.path = file_path
        self.augment_transforms = augment_transforms
        self.augment_bool = augment_bool

    def __len__(self):
        return len(self.input_img)

    def contrast_transform(self, image, contrast):
        """
        Apply the given contrast enhancement to the grayscale (channel mean) image.

        Mirrors CLAHE() / transform_image() in transform/image_processing.py:
        - "Soft": CLAHE (clip_limit=0.1, nbins=128) + median filter
        - "Strong": CLAHE (clip_limit=0.6, nbins=48) + median filter
        - None: CLAHE (clip_limit=0.1, nbins=128) without median filter

        Returns a (H, W) grayscale tensor.
        """
        image = torch.mean(image, dim=0).numpy()

        if contrast == "Soft" or contrast is None:
            clahe_image = ski.exposure.equalize_adapthist(image, clip_limit=0.1, nbins=128)
        elif contrast == "Strong":
            clahe_image = ski.exposure.equalize_adapthist(image, clip_limit=0.6, nbins=48)
        else:
            raise ValueError("Invalid contrast option. Must be None, 'Soft', or 'Strong'.")

        if contrast is not None:
            clahe_image = ski.filters.median(clahe_image, ski.morphology.disk(2))

        return torch.tensor(clahe_image, dtype=torch.float32)

    def geo_transforms(self, image, segment):
        """Random rotation (+-5 deg) and optional horizontal flip, applied identically to both tensors."""
        angle = float(torch.empty(1).uniform_(-5, 5).item())
        image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
        segment = TF.rotate(segment, angle, interpolation=TF.InterpolationMode.NEAREST)

        if HFLIP and torch.rand(1).item() > 0.5:
            image, segment = TF.hflip(image), TF.hflip(segment)

        return image, segment

    def __getitem__(self, idx):
        # Stored arrays are (H, W, C) and (H, W); convert to channel-first float tensors
        image = torch.from_numpy(self.input_img[idx].astype(np.float32)).permute(2, 0, 1).div(IMAGE_SCALE)
        image = TF.resize(image, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=True)
        segment = resize_mask(torch.from_numpy(self.segment[idx]).float().unsqueeze(0))

        if self.augment_bool:
            image, segment = self.geo_transforms(image, segment)

        # Foreground mask, taken before photometric augmentation (which can lift the background)
        mask = image[0] != 0

        # Photometric augmentation runs on the colour image, before the grayscale contrast transform
        if self.augment_bool:
            image = self.augment_transforms(image)

        # Contrast enhancement, then zero the background (as transform_image does)
        image = self.contrast_transform(torch.clamp(image, 0.0, 1.0), CONTRAST)
        image[~mask] = 0.0

        return image.unsqueeze(0), segment, tubed_skeleton(segment), self.path[idx]

# ============================================================================
# DATA AUGMENTATION
# ============================================================================

# Photometric augmentation of the colour image (geometry is handled in geo_transforms).
augment_transforms = v2.Compose([
    v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.75, 1.25))], p=0.3),
    v2.RandomAutocontrast(p=0.2),
    v2.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
    v2.RandomGrayscale(p=0.2),
])

# ============================================================================
# CREATE DATASETS AND DATALOADERS
# ============================================================================

print("\nCreating datasets and dataloaders...")

train_dataset = CustomDataset(train_file_list, train_segment_list, train_path_list,
                              augment_transforms, augment_bool=True)
test_dataset = CustomDataset(test_file_list, test_segment_list, test_path_list,
                             None, augment_bool=False)

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=NUM_WORKERS)

print(f"Training batches: {len(train_dataloader)}")
print(f"Testing batches: {len(test_dataloader)}")

# ============================================================================
# PREVIEW DATA (Optional)
# ============================================================================

if SHOW_PREVIEW or SAVE_PREVIEW:
    print("\nGenerating data preview...")
    image_batch, segment_batch, skeleton_batch, path_batch = next(iter(train_dataloader))

    fig, axes = plt.subplots(2, 4, figsize=(16, 5))
    for ax in axes.ravel():
        ax.axis('off')
    for i, ax in enumerate(axes.ravel()[:len(image_batch)]):
        ax.imshow(image_batch[i, 0], cmap='gray')
        ax.imshow(np.ma.masked_equal(segment_batch[i, 0].numpy(), 0), cmap='autumn', alpha=0.4)
        ax.imshow(np.ma.masked_equal(skeleton_batch[i, 0].numpy(), 0), cmap='cool', vmin=0, vmax=1)

    plt.tight_layout()

    if SAVE_PREVIEW:
        preview_path = os.path.join(OUTPUT_DIR, f"segmentation_training_preview_fold{FOLD}.png")
        plt.savefig(preview_path, dpi=150, bbox_inches='tight')
        print(f"Preview saved to: {preview_path}")

    wandb.log({"preview/training_data": wandb.Image(fig)})

    if SHOW_PREVIEW:
        plt.show()
    else:
        plt.close()

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def build_segmentation_model(encoder_weights="imagenet"):
    """
    UNet++ with an EfficientNet-b0 encoder for single-channel (grayscale) input.

    With in_channels=1, smp sums the pretrained RGB filters of the first convolution.
    That is exactly the response of the RGB network to a gray image copied into all
    three channels, so the ImageNet features carry over unchanged. No coordinate
    channels are added: vein segmentation is a local, translation-equivariant problem,
    and the wing-level shape prior lives in the landmark model instead.
    """
    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b0",
        encoder_weights=encoder_weights,
        in_channels=1,
        classes=1,  # Binary vein segmentation (logits)
    )


def load_warmstart_weights(model, weights_path):
    """
    Warm-start a model from a state_dict, skipping tensors whose shapes do
    not match the target model (adapted from predictor/landmark.py).

    Weights of the previous CoordConv model are converted: the "base_model."
    prefix of its wrapper is dropped, and of its 3-channel first convolution
    (image, x, y) only the image channel is kept.
    """
    state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    state_dict = {k.removeprefix("base_model."): v for k, v in state_dict.items()}
    model_dict = model.state_dict()

    filtered_dict = {}
    for k, v in state_dict.items():
        if k in model_dict and v.dim() == 4 and v.shape[1] == 3 and model_dict[k].shape[1] == 1:
            v = v[:, :1]  # first convolution of the CoordConv model: keep the image channel
        if k in model_dict and v.shape == model_dict[k].shape:
            filtered_dict[k] = v
    skipped = sorted(set(state_dict) - set(filtered_dict))

    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)
    print(f"Warm-start: loaded {len(filtered_dict)}/{len(model_dict)} tensors from {weights_path}")
    if skipped:
        print(f"Warm-start: skipped (shape mismatch or unknown key): {skipped}")


print("\nCreating segmentation model...")

model = build_segmentation_model().to(DEVICE)

if RETRAIN:
    load_warmstart_weights(model, RETRAIN_WEIGHTS)

n_parameters = sum(p.numel() for p in model.parameters())
print(f"Model created with {n_parameters} parameters")
wandb.config.update({"n_parameters": n_parameters})

# ============================================================================
# LOSS FUNCTION
# ============================================================================

def soft_dice_loss(probs, target, smooth=1.0):
    """Soft Dice loss, 1 - Dice, pooled over the batch."""
    intersection = (probs * target).sum()
    return 1 - (2.0 * intersection + smooth) / (probs.sum() + target.sum() + smooth)


def skeleton_recall_loss(probs, skeleton, smooth=1.0):
    """
    Skeleton Recall Loss (Kirchhoff et al. 2024, Eq. 1): soft recall of the predicted
    probabilities on the precomputed tubed skeleton of the ground truth,

        L = 1 - sum(Y_skel * pred) / sum(Y_skel)

    The prediction enters as a continuous probability; it is never skeletonized or
    thresholded, which keeps the term differentiable and cheap.
    """
    return 1 - ((probs * skeleton).sum() + smooth) / (skeleton.sum() + smooth)


def custom_loss(logits, target, skeleton):
    """
    Combined vein loss:
    BCE_WEIGHT * BCE + DICE_WEIGHT * Dice + SKELETON_WEIGHT * Skeleton Recall.

    Returns the total loss and the three unweighted terms (for logging).
    """
    probs = torch.sigmoid(logits)
    terms = (F.binary_cross_entropy_with_logits(logits, target),
             soft_dice_loss(probs, target),
             skeleton_recall_loss(probs, skeleton))
    total = BCE_WEIGHT * terms[0] + DICE_WEIGHT * terms[1] + SKELETON_WEIGHT * terms[2]
    return total, terms


def _check_loss_is_differentiable():
    """Verify that the skeleton term alone contributes a non-zero gradient on the skeleton."""
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    skeleton = torch.zeros(2, 1, 16, 16)
    skeleton[:, :, 7:9, :] = 1.0
    skeleton_recall_loss(torch.sigmoid(logits), skeleton).backward()
    grad_on_skeleton = logits.grad[skeleton > 0].abs().sum().item()
    assert grad_on_skeleton > 0, "skeleton_recall_loss produces no gradient"
    print(f"Loss check: skeleton term is differentiable "
          f"(gradient mass on skeleton = {grad_on_skeleton:.4f})")


_check_loss_is_differentiable()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def vein_metrics(probs, target, threshold=0.5):
    """
    Per-image metrics of the thresholded prediction, (B,) arrays each.

    - dice, iou: overlap of the masks. Both barely change when a vein is cut.
    - skel_recall: fraction of the ground truth skeleton covered by the prediction
      (topology sensitivity; drops when veins are broken or missing).
    - skel_precision: fraction of the predicted skeleton inside the ground truth
      (drops with spurious branches).
    - cldice: harmonic mean of both (Shit et al. 2021).
    - component_error: |connected vein components in prediction - in ground truth|
      (Betti-0 error). Skeleton recall only loses the length of a gap; a cut vein
      adds a whole component.
    Images without veins in the relevant mask give NaN for that metric.
    """
    pred = (probs > threshold).squeeze(1).cpu().numpy()
    true = (target > 0.5).squeeze(1).cpu().numpy()
    out = {k: [] for k in ("dice", "iou", "skel_recall", "skel_precision", "cldice", "component_error")}

    with np.errstate(invalid="ignore", divide="ignore"):
        for p, t in zip(pred, true):
            inter, union = (p & t).sum(), (p | t).sum()
            recall = (skeletonize(t) & p).sum() / skeletonize(t).sum()
            precision = (skeletonize(p) & t).sum() / skeletonize(p).sum()
            out["dice"].append(2 * inter / (p.sum() + t.sum()))
            out["iou"].append(inter / union)
            out["skel_recall"].append(recall)
            out["skel_precision"].append(precision)
            # clDice is 0 when the prediction misses all veins (no predicted skeleton),
            # and undefined (NaN) only without ground truth veins
            p0 = 0.0 if np.isnan(precision) else precision
            out["cldice"].append(np.nan if np.isnan(recall)
                                 else 2 * recall * p0 / (recall + p0) if recall + p0 > 0 else 0.0)
            out["component_error"].append(abs(label(p).max() - label(t).max()))

    return {k: np.array(v, dtype=float) for k, v in out.items()}

# ============================================================================
# TRAINING SETUP
# ============================================================================

def lr_lambda(current_epoch):
    """Learning rate schedule with warmup and cosine decay."""
    if current_epoch < WARMUP_EPOCHS:
        return WARMUP_FACTOR + (1 - WARMUP_FACTOR) * (current_epoch / WARMUP_EPOCHS)
    progress = (current_epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return 0.5 * (1 + math.cos(math.pi * progress))


optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_loop(dataloader, model, epoch):
    """Training loop for one epoch."""
    model.train()
    totals = np.zeros(4)  # total, BCE, Dice, SkelRecall

    for img, y, skel, path in dataloader:
        img, y, skel = img.to(DEVICE), y.to(DEVICE), skel.to(DEVICE)

        loss, terms = custom_loss(model(img), y, skel)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        totals += [loss.item()] + [t.item() for t in terms]

    totals /= len(dataloader)
    print(f"Training Epoch {epoch}: Loss: {totals[0]:.3f} "
          f"(BCE {totals[1]:.3f}, Dice {totals[2]:.3f}, SkelRecall {totals[3]:.3f})")
    wandb.log({"epoch": epoch, "train/loss": totals[0], "train/bce": totals[1],
               "train/dice_loss": totals[2], "train/skel_recall_loss": totals[3],
               "train/lr": optimizer.param_groups[0]["lr"]})
    scheduler.step()


def test_loop(dataloader, model, epoch):
    """Validation loop for one epoch: loss and per-image vein metrics. Returns the metrics."""
    model.eval()
    total_loss = 0
    metrics = []

    with torch.no_grad():
        for img, y, skel, path in dataloader:
            img, y, skel = img.to(DEVICE), y.to(DEVICE), skel.to(DEVICE)

            logits = model(img)
            total_loss += custom_loss(logits, y, skel)[0].item()
            metrics.append(vein_metrics(torch.sigmoid(logits), y))

    metrics = {k: float(np.nanmean(np.concatenate([m[k] for m in metrics]))) for k in metrics[0]}
    metrics["loss"] = total_loss / len(dataloader)

    print(f"Testing {epoch}: Loss: {metrics['loss']:.3f}, Dice: {metrics['dice']:.3f}, "
          f"IoU: {metrics['iou']:.3f}, Skel recall: {metrics['skel_recall']:.3f}, "
          f"Skel precision: {metrics['skel_precision']:.3f}, clDice: {metrics['cldice']:.3f}, "
          f"Component error: {metrics['component_error']:.2f}")
    print("-------------------")
    wandb.log({"epoch": epoch, **{f"test/{k}": v for k, v in metrics.items()}})
    return metrics

# ============================================================================
# TRAINING
# ============================================================================

print(f"\n{'='*60}")
print("STARTING TRAINING")
print(f"{'='*60}\n")

for t in range(EPOCHS):
    train_loop(train_dataloader, model, t)
    metrics = test_loop(test_dataloader, model, t)

# ============================================================================
# SAVE MODEL
# ============================================================================

print(f"\n{'='*60}")
print("SAVING MODEL")
print(f"{'='*60}\n")

model_path = os.path.join(OUTPUT_DIR, f"segmentation_fold-{FOLD}.pth")
torch.save(model, model_path)
print(f"Full model saved to: {model_path}")

weights_path = os.path.join(OUTPUT_DIR, f"segmentation_weights_fold-{FOLD}.pth")
torch.save(model.state_dict(), weights_path)
print(f"Model weights saved to: {weights_path}")

# Metrics of the final epoch on the test fold
metrics_path = os.path.join(OUTPUT_DIR, f"evaluation_metrics_fold-{FOLD}.json")
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"Evaluation metrics saved to: {metrics_path}")

test_files_path = os.path.join(OUTPUT_DIR, f"segmentation_test_files_fold-{FOLD}_{EXPERIMENT}.npy")
np.save(test_files_path, np.asarray([str(x) for x in test_path_list]))
print(f"Test file list saved to: {test_files_path}")

# Upload the weights and test file list as a versioned model artifact. The metadata holds
# the final test metrics and the weights' MD5, which the landmark runs record as
# "segmentation_weights_md5" to identify the segmentation model they were trained with.
if WANDB_LOG_MODEL:
    with open(weights_path, "rb") as f:
        weights_md5 = hashlib.md5(f.read()).hexdigest()
    artifact = wandb.Artifact(f"segmentation-{EXPERIMENT}-fold{FOLD}", type="model",
                              metadata={**metrics, "weights_md5": weights_md5})
    artifact.add_file(weights_path)
    artifact.add_file(test_files_path)
    run.log_artifact(artifact)

# ============================================================================
# VISUALIZATION
# ============================================================================

if SHOW_PREVIEW or SAVE_PREVIEW:
    print("\nGenerating prediction visualization...")
    model.eval()
    test_input, ground_truth, _, _ = next(iter(test_dataloader))
    with torch.no_grad():
        prediction = torch.sigmoid(model(test_input.to(DEVICE))).cpu()

    n = min(8, len(test_input))
    fig, axes = plt.subplots(n, 4, figsize=(12, 1.6 * n), squeeze=False)
    for i in range(n):
        panels = [(test_input[i, 0], "gray", "Input Image", None),
                  (prediction[i, 0], "gist_yarg", "Predicted Mask", None),
                  (ground_truth[i, 0], "gist_yarg", "Ground Truth", None),
                  (ground_truth[i, 0] - prediction[i, 0], "seismic", "Difference", (-1, 1))]
        for ax, (data, cmap, title, lim) in zip(axes[i], panels):
            ax.imshow(data, cmap=cmap, vmin=lim and lim[0], vmax=lim and lim[1])
            ax.set_title(title)
            ax.axis('off')

    plt.tight_layout()

    if SAVE_PREVIEW:
        viz_path = os.path.join(OUTPUT_DIR, f"predictions_fold-{FOLD}.png")
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        print(f"Predictions visualization saved to: {viz_path}")

    wandb.log({"preview/predictions": wandb.Image(fig)})

    if SHOW_PREVIEW:
        plt.show()
    else:
        plt.close()

wandb.finish()

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}\n")
