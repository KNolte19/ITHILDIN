# SPDX-FileCopyrightText: 2026 Kristopher Nolte
# SPDX-License-Identifier: AGPL-3.0-only

"""
ITHILDIN Landmark Model Training Script (Local Version)

This script trains a landmark detection model for wing analysis using a stacked
Hourglass network (Newell et al. 2016) with intermediate supervision.
It's designed to run locally with direct access to the training data in the repository.
Hyperparameters, per-epoch metrics, previews and the trained weights are tracked with
Weights & Biases (see WANDB_MODE).

For Colab version with Google Drive integration, use train_landmark_model_colab.ipynb instead.

Author: ITHILDIN Project
"""

import os
import torch
import math
import numpy as np
import matplotlib.pyplot as plt
import skimage as ski
import albumentations as A
from sklearn.model_selection import KFold
import torchvision.transforms.functional as TF
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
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
NUM_WORKERS = 0  # DataLoader workers (0 is safest on macOS/MPS)

# ============================================================================
# CONFIGURATION PARAMETERS - Modify these for your experiment
# ============================================================================

# Model Architecture Parameters (stacked Hourglass, Newell et al. 2016)
N_LANDMARKS = 11   # Number of landmarks to detect (must match the annotation CSV)
HG_STACKS = 2      # Number of stacked hourglasses, each with its own supervised output
HG_DEPTH = 4       # Downsampling levels per hourglass (lowest level at stride 2 * 2^4 = 32)
HG_CHANNELS = 64   # Feature channels inside the hourglasses (128 if GPU memory allows)
HM_STRIDE = 2      # The network works at 1/2 resolution (120 x 240) to save memory; the heads'
                   # heatmaps are upsampled x2 (bilinear) inside the model, so every output,
                   # target and coordinate stays at IMAGE_HEIGHT x IMAGE_WIDTH (240 x 480)

# Heatmap target / decoding (at IMAGE_HEIGHT x IMAGE_WIDTH)
HM_SIGMA = 2.0          # Gaussian blur sigma applied to the 3x3 landmark marks, in pixels
HM_KERNEL = 2 * math.ceil(3 * HM_SIGMA) + 1  # Blur kernel covering +-3 sigma (13 for sigma 2)
SOFTARGMAX_RADIUS = 5   # Half-width of the local soft-argmax window, in pixels (~2.5 sigma)

# Training Hyperparameters
LEARNING_RATE = 1e-4  # Initial learning rate
EPOCHS = 32  # Number of training epochs
BATCH_SIZE = 4  # Batch size for training
IMAGE_HEIGHT, IMAGE_WIDTH = 240, 480  # Input image dimensions (stored arrays must match)

# Image Processing Settings
CONTRAST = None # Deprecated, kept for compatibility with older scripts, all models use None

# Augmentation
HFLIP = True  # Mirror wings at random. Set False if deployment mirrors all wings to one side;
              # the flip otherwise weakens the absolute-position prior of CoordConv.

# Loss Function Parameters
ALPHA = 0.5  # Weight balance: ALPHA * weighted Dice loss + (1 - ALPHA) * Adaptive Wing loss
DICE_W = 10.0  # Dice weight map: 1 + DICE_W * (union of all landmark targets)

# Adaptive Wing Loss parameters (Wang et al. 2019, arXiv:1904.07399)
AWING_OMEGA = 14.0    # Scale of the logarithmic regime
AWING_THETA = 0.5     # Error threshold between the logarithmic and linear regime
AWING_EPSILON = 1.0   # Curvature of the logarithmic regime
AWING_ALPHA = 2.1     # Exponent; must stay above the maximum target value (1.0)
AWING_USE_WLM = True  # Apply the paper's Weighted Loss Map (Sec. 4.5)
AWING_W = 10.0        # Loss map weight: loss * (W * M + 1)
AWING_WLM_THRESHOLD = 0.2  # Threshold on the 3x3 grey-dilated target that defines M

# Learning Rate Scheduler Parameters
WARMUP_EPOCHS = None  # Will be auto-calculated as 25% of total epochs if None
WARMUP_FACTOR = 0.1  # Starting learning rate multiplier for warmup

# Cross-Validation Settings
K_FOLDS = 5  # Number of folds for cross-validation
FOLD = 0  # Which fold to train on (0 to K_FOLDS-1)

# Segmentation Model (required input to the landmark pipeline)
# The frozen vein segmentation model provides the vein probability map channel; train it
# first with train_segment_model_local.py or point this at existing family weights.
SEGMENTATION_WEIGHTS = os.path.join(DATA_PATH, "segmentation_weights_fold-0.pth")
SEG_HEIGHT, SEG_WIDTH = 320, 640  # Input size of the segmentation model (as in its training script)

# Transfer Learning Settings
RETRAIN = True  # True: warm-start from RETRAIN_WEIGHTS. False: random initialization.
RETRAIN_WEIGHTS = "./training/models_mosquito/landmark_weights_fold-0_data_mosquito.pth"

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

# Auto-calculate warmup epochs if not specified
if WARMUP_EPOCHS is None:
    WARMUP_EPOCHS = int(np.ceil(EPOCHS * 0.25))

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
print(f"ITHILDIN LANDMARK MODEL TRAINING")
print(f"{'='*60}")
print(f"Experiment: {EXPERIMENT}")
print(f"Data Path: {DATA_PATH}")
print(f"N Landmarks: {N_LANDMARKS}")
print(f"Model: {HG_STACKS}-stack Hourglass, depth {HG_DEPTH}, {HG_CHANNELS} channels, stride {HM_STRIDE}")
print(f"Heatmaps: {IMAGE_HEIGHT}x{IMAGE_WIDTH}, sigma {HM_SIGMA}, kernel {HM_KERNEL}")
print(f"Contrast: {CONTRAST} (landmark)")
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")
print(f"Learning Rate: {LEARNING_RATE}")
print(f"Fold: {FOLD} (of {K_FOLDS} folds, 0-indexed)")
print(f"Loss: {ALPHA} * Dice + {1 - ALPHA} * AdaptiveWing "
      f"(WLM {'on, W=' + str(AWING_W) if AWING_USE_WLM else 'off'})")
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
    job_type="landmark", group=f"{EXPERIMENT}_landmark", name=f"{EXPERIMENT}_landmark_fold{FOLD}",
)

# Per-epoch metrics are plotted against the epoch; the run summary keeps the best test values
wandb.define_metric("epoch")
wandb.define_metric("train/*", step_metric="epoch")
wandb.define_metric("test/*", step_metric="epoch")
wandb.define_metric("test/error_mean_px", step_metric="epoch", summary="min")
wandb.define_metric("test/error_median_px", step_metric="epoch", summary="min")

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading training data...")

# Construct data paths
data_prefix = os.path.join(DATA_PATH, f"forlandmark_{EXPERIMENT}")
file_list = np.load(f"{data_prefix}_images.npy")
heatmap_list = np.load(f"{data_prefix}_heatmap.npy")
path_list = np.load(f"{data_prefix}_paths.npy")

print(f"Loaded {len(file_list)} images")
print(f"Image shape: {file_list.shape}")
print(f"Heatmap shape: {heatmap_list.shape}")
# Landmark coordinates live in the IMAGE_HEIGHT x IMAGE_WIDTH frame of the stored landmark
# maps. Images may be stored at another size with the same aspect ratio; they are resized
# to SEG_HEIGHT x SEG_WIDTH for the segmentation model and to this frame for the landmark model.
assert heatmap_list.shape[1:3] == (IMAGE_HEIGHT, IMAGE_WIDTH), "Landmark maps must be IMAGE_HEIGHT x IMAGE_WIDTH"
assert file_list.shape[1] * IMAGE_WIDTH == file_list.shape[2] * IMAGE_HEIGHT, "Image aspect ratio must match"

# ============================================================================
# SPLIT DATA INTO FOLDS
# ============================================================================

print(f"\nSplitting data into {K_FOLDS} folds...")

kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
train_idx, test_idx = list(kf.split(np.arange(len(file_list))))[FOLD]

train_file_list, test_file_list = file_list[train_idx], file_list[test_idx]
train_label_list, test_label_list = heatmap_list[train_idx], heatmap_list[test_idx]
train_path_list, test_path_list = path_list[train_idx], path_list[test_idx]

print(f"Training samples: {len(train_file_list)}")
print(f"Testing samples: {len(test_file_list)}")
wandb.config.update({"n_train": len(train_idx), "n_test": len(test_idx)})

# ============================================================================
# HEATMAP TARGETS
# ============================================================================

def landmarks_from_marks(marks):
    """
    Landmark coordinates from the (augmented) landmark marks (K, H, W).

    Each channel holds one 3x3 mark; its intensity-weighted centroid is the landmark
    position, (x, y) in pixels. It is exact for the stored marks and follows them
    through bilinear rotation. Empty channels (missing landmarks) return NaN.
    """
    total = marks.sum(dim=(-2, -1))
    yy = torch.arange(marks.shape[-2], dtype=marks.dtype)
    xx = torch.arange(marks.shape[-1], dtype=marks.dtype)
    x = (marks.sum(-2) * xx).sum(-1) / total
    y = (marks.sum(-1) * yy).sum(-1) / total
    return torch.stack([x, y], dim=-1)  # (K, 2); 0/0 gives NaN


def marks_to_heatmaps(marks):
    """
    Gaussian heatmap targets from the landmark marks (K, H, W).

    The marks are blurred with a Gaussian (HM_SIGMA) whose kernel spans +-3 sigma, so
    the target falls smoothly to ~0 instead of being cut off at the kernel edge. Each
    channel is then scaled to a peak of 1, the range Adaptive Wing expects.
    """
    heatmaps = TF.gaussian_blur(marks, kernel_size=HM_KERNEL, sigma=HM_SIGMA)
    peak = heatmaps.amax(dim=(-2, -1), keepdim=True)
    return torch.where(peak > 0, heatmaps / peak.clamp(min=1e-12), torch.zeros_like(heatmaps))

# ============================================================================
# DATASET CLASS
# ============================================================================

class CustomDataset(Dataset):
    """
    Custom Dataset for landmark detection training.

    Expected inputs:
    - file_image: array-like of shape (N, H, W, C) with values in [0, 255]
    - file_heatmap: array-like of shape (N, H, W, K) with one 3x3 mark (value 1) per landmark
    - file_path: array-like of shape (N,) with image paths
    - augment_transforms: torchvision transforms for augmentation
    - augment_bool: whether to apply augmentations

    Returns (image (1, stored H, stored W), heatmap (K, IMAGE_HEIGHT, IMAGE_WIDTH),
    coords (K, 2) as (x, y) in IMAGE_HEIGHT x IMAGE_WIDTH pixels, path).
    """
    def __init__(self, file_image, file_heatmap, file_path, augment_transforms, augment_bool=False):
        self.input_img = file_image
        self.heatmap = file_heatmap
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

    def geo_transforms(self, image, marks, mask):
        """Random rotation (+-5 deg) and optional horizontal flip, applied identically to all tensors."""
        angle = float(torch.empty(1).uniform_(-5, 5).item())
        image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
        marks = TF.rotate(marks, angle, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)

        if HFLIP and torch.rand(1).item() > 0.5:
            image, marks, mask = TF.hflip(image), TF.hflip(marks), TF.hflip(mask)

        return image, marks, mask

    def __getitem__(self, idx):
        # Stored arrays are (H, W, C); convert to channel-first float tensors
        image = torch.from_numpy(self.input_img[idx].astype(np.float32)).permute(2, 0, 1).div(255.0)
        marks = torch.from_numpy(self.heatmap[idx].astype(np.float32)).permute(2, 0, 1)  # (K, H, W)
        mask = (image[0] != 0).float().unsqueeze(0)  # (1, H, W) foreground mask

        # Augmentation runs on the colour image, before the grayscale contrast transform
        if self.augment_bool:
            image, marks, mask = self.geo_transforms(image, marks, mask)
            image = self.augment_transforms(image)

        coords = landmarks_from_marks(marks)
        heatmap = marks_to_heatmaps(marks)

        # Contrast enhancement, then zero the background (as transform_image does)
        image = self.contrast_transform(torch.clamp(image, 0.0, 1.0), CONTRAST)
        image[~mask[0].round().bool()] = 0.0

        return image.unsqueeze(0), heatmap, coords, self.path[idx]

# ============================================================================
# DATA AUGMENTATION
# ============================================================================

# Photometric augmentation of the colour image (geometry is handled in geo_transforms).
# Hue, saturation and grayscale changes alter the channel mean, so they still vary the
# grayscale image the model sees after the contrast transform.
augment_transforms = v2.Compose([
    v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.75, 1.25))], p=0.3),
    v2.RandomAutocontrast(p=0.2),
    v2.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
    v2.RandomGrayscale(p=0.2),
])

# Simulated vein segmentation errors: broken, missing, thickened and thinned veins (training only)
segment_trans = A.Compose([
    A.PixelDropout(dropout_prob=0.1, p=0.5),
    A.CoarseDropout(p=1, num_holes_range=(3, 15), hole_height_range=(5, 25), hole_width_range=(5, 25)),
    A.Morphological(scale=(1, 3), operation="dilation", p=0.5),
    A.Morphological(scale=(1, 3), operation="erosion", p=0.5),
    A.MedianBlur((3, 5), p=0.75),
])

# ============================================================================
# CREATE DATASETS AND DATALOADERS
# ============================================================================

print("\nCreating datasets and dataloaders...")

train_dataset = CustomDataset(train_file_list, train_label_list, train_path_list,
                              augment_transforms, augment_bool=True)
test_dataset = CustomDataset(test_file_list, test_label_list, test_path_list,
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

# The image is drawn in the IMAGE_HEIGHT x IMAGE_WIDTH landmark frame, whatever its stored size
IMG_EXTENT = (-0.5, IMAGE_WIDTH - 0.5, IMAGE_HEIGHT - 0.5, -0.5)

if SHOW_PREVIEW or SAVE_PREVIEW:
    print("\nGenerating data preview...")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))

    image_batch, heatmap_batch, coord_batch, path_batch = next(iter(train_dataloader))

    for i, ax in enumerate(axes.ravel()[:len(image_batch)]):
        ax.imshow(image_batch[i, 0], cmap='gray', extent=IMG_EXTENT)
        ax.imshow(heatmap_batch[i].amax(0), cmap='Blues', alpha=0.5)
        ax.scatter(coord_batch[i, :, 0], coord_batch[i, :, 1], s=6, c='r')
        ax.axis('off')

    plt.tight_layout()

    if SAVE_PREVIEW:
        preview_path = os.path.join(OUTPUT_DIR, f"landmark_training_preview_fold{FOLD}.png")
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

class CoordConv(nn.Module):
    """
    CoordConv layer that appends normalized x and y coordinate channels
    to the input tensor before applying a standard 2D convolution.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(CoordConv, self).__init__()
        self.conv = nn.Conv2d(in_channels + 2, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=x.device),
            torch.linspace(-1, 1, width, device=x.device),
            indexing="ij"
        )
        coords = torch.stack([xx, yy]).unsqueeze(0).expand(batch_size, 2, height, width)
        return self.conv(torch.cat([x, coords], dim=1))


def norm_relu(channels):
    """GroupNorm + ReLU; GroupNorm instead of BatchNorm because of the small batch size."""
    return nn.Sequential(nn.GroupNorm(8, channels), nn.ReLU(inplace=True))


class Residual(nn.Module):
    """Pre-activation bottleneck residual block (Newell et al. 2016, Fig. 4)."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = out_channels // 2
        self.body = nn.Sequential(
            norm_relu(in_channels), nn.Conv2d(in_channels, mid, 1),
            norm_relu(mid), nn.Conv2d(mid, mid, 3, padding=1),
            norm_relu(mid), nn.Conv2d(mid, out_channels, 1),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.body(x) + self.skip(x)


class Hourglass(nn.Module):
    """
    One recursive hourglass module: a residual skip branch at the current
    resolution plus a max-pooled branch that recurses `depth` times.
    """
    def __init__(self, depth, channels):
        super().__init__()
        self.skip = Residual(channels, channels)
        self.down = Residual(channels, channels)
        self.inner = Hourglass(depth - 1, channels) if depth > 1 else Residual(channels, channels)
        self.up = Residual(channels, channels)

    def forward(self, x):
        low = self.up(self.inner(self.down(F.max_pool2d(x, 2, ceil_mode=True))))
        return self.skip(x) + F.interpolate(low, size=x.shape[2:], mode='nearest')


class StackedHourglass(nn.Module):
    """
    Stacked Hourglass network (Newell et al. 2016) for landmark localization,
    conditioned on CoordConv channels and the vein probability map.

    The stem reduces the input by HM_STRIDE, and all features live at that resolution:
    full-resolution 64-channel feature maps dominated the memory. Each hourglass pools
    down HG_DEPTH times, so the lowest level sits at stride HM_STRIDE * 2^HG_DEPTH and
    the receptive field spans the whole wing. Every stack emits heatmaps that are
    supervised (intermediate supervision) and mapped back into the feature stream
    by 1x1 convolutions, so later stacks can refine earlier predictions.

    The heatmaps are upsampled to the input size (bilinear, pixel-centre aligned) before
    they are returned, so targets, loss, decoding and deployment all work at the input
    resolution. A sigma-2 target is reproduced by a half-resolution map to within
    0.04 px after this upsampling, so the stride costs no localization precision.

    The heads are linear (no activation), as assumed by the Adaptive Wing loss.
    """
    def __init__(self, in_channels=1, num_stacks=HG_STACKS, depth=HG_DEPTH,
                 channels=HG_CHANNELS, output_channels=N_LANDMARKS):
        super().__init__()
        self.num_stacks = num_stacks

        # +1 input channel for the vein probability map
        self.stem = nn.Sequential(
            CoordConv(in_channels + 1, channels // 2, kernel_size=7, stride=HM_STRIDE, padding=3),
            Residual(channels // 2, channels),
            Residual(channels, channels),
        )
        self.hourglasses = nn.ModuleList([Hourglass(depth, channels) for _ in range(num_stacks)])
        self.features = nn.ModuleList([
            nn.Sequential(Residual(channels, channels), nn.Conv2d(channels, channels, 1), norm_relu(channels))
            for _ in range(num_stacks)
        ])
        self.heads = nn.ModuleList([nn.Conv2d(channels, output_channels, 1) for _ in range(num_stacks)])
        self.merge_features = nn.ModuleList([nn.Conv2d(channels, channels, 1) for _ in range(num_stacks - 1)])
        self.merge_heatmaps = nn.ModuleList([nn.Conv2d(output_channels, channels, 1) for _ in range(num_stacks - 1)])

    def forward(self, image, segmentation):
        """
        Args:
            image: Input image tensor of shape (B, C, H, W)
            segmentation: Vein probability map of shape (B, 1, H, W)

        Returns:
            List of HG_STACKS heatmap tensors (B, output_channels, H, W) at the input
            resolution; the last one is the final prediction.
        """
        x = self.stem(torch.cat([image, segmentation], dim=1))
        outputs = []
        for i in range(self.num_stacks):
            feat = self.features[i](self.hourglasses[i](x))
            heatmaps = self.heads[i](feat)
            outputs.append(F.interpolate(heatmaps, size=image.shape[2:], mode="bilinear", align_corners=False))
            if i < self.num_stacks - 1:  # merge at the internal resolution
                x = x + self.merge_features[i](feat) + self.merge_heatmaps[i](heatmaps)
        return outputs

# ============================================================================
# LOSS FUNCTION
# ============================================================================

class AdaptiveWingLoss(torch.nn.Module):
    """
    Adaptive Wing Loss for heatmap regression (Wang et al. 2019, arXiv:1904.07399).

        AWing(y, y_hat) = omega * ln(1 + |(y - y_hat) / epsilon| ^ (alpha - y))   if |y - y_hat| < theta
                          A * |y - y_hat| - C                                      otherwise

    A and C are chosen so the two branches meet with matching value and slope at
    theta, which is what keeps the loss C1:

        A = omega * (1 / (1 + (theta/epsilon)^(alpha-y))) * (alpha-y) * (theta/epsilon)^(alpha-y-1) / epsilon
        C = theta * A - omega * ln(1 + (theta/epsilon)^(alpha-y))

    The exponent (alpha - y) is what makes the loss adaptive: it is close to 2 on
    background pixels, where the loss then behaves like MSE and tolerates small
    errors, and smaller on peak pixels, where the loss approaches L1 and keeps a
    near-constant gradient on small errors.

    As in the paper, the loss is applied to the raw (linear) network output.
    The logarithmic branch divides the error by epsilon (the widely circulated
    third-party implementation divides by omega, which breaks continuity at theta),
    and the loss is evaluated elementwise so the Weighted Loss Map applies per pixel.

    Requires targets in [0, 1]; AWING_ALPHA must exceed the largest target value.
    """

    def __init__(self, omega=AWING_OMEGA, theta=AWING_THETA, epsilon=AWING_EPSILON,
                 alpha=AWING_ALPHA, W=AWING_W, wlm_threshold=AWING_WLM_THRESHOLD):
        super(AdaptiveWingLoss, self).__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha
        self.W = W
        self.wlm_threshold = wlm_threshold

    def loss_map(self, pred, target):
        """Per-pixel Adaptive Wing Loss, shape (B, C, H, W)."""
        delta = (target - pred).abs()
        expo = self.alpha - target

        # Logarithmic regime, for errors below theta
        loss1 = self.omega * torch.log1p(torch.pow(delta / self.epsilon, expo))

        # Linear regime, for errors at or above theta
        A = self.omega * (1.0 / (1.0 + torch.pow(self.theta / self.epsilon, expo))) * expo * \
            torch.pow(self.theta / self.epsilon, expo - 1.0) / self.epsilon
        C = self.theta * A - self.omega * torch.log1p(torch.pow(self.theta / self.epsilon, expo))

        return torch.where(delta < self.theta, loss1, A * delta - C)

    def weight_map(self, target):
        """
        Weighted Loss Map M (Wang et al. 2019, Sec. 4.5): 1 wherever a 3x3 grey
        dilation (max_pool2d, kernel 3, stride 1) of the target exceeds the threshold.
        Computed per channel, so each landmark is weighted on its own neighbourhood.
        """
        dilated = F.max_pool2d(target, kernel_size=3, stride=1, padding=1)
        return (dilated > self.wlm_threshold).float()

    def forward(self, pred, target, mask=None):
        loss = self.loss_map(pred, target)
        if mask is not None:
            loss = loss * (self.W * mask + 1.0)  # Weighted Loss Map: loss * (W * M + 1)
        return loss.mean()


AdapWingLoss = AdaptiveWingLoss()


def weighted_dice_loss(pred, target, smooth=1.0):
    """
    Weighted soft Dice loss, 1 - Dice, computed per landmark channel.

    The weight map is 1 everywhere plus DICE_W on the union of all landmark targets.
    - Background weight 1: predicted mass anywhere off the landmark is penalized.
    - Extra weight on the other landmarks: for channel k, mass placed on landmark j
      enters the denominator with weight 1 + DICE_W, which penalizes landmark confusion.

    The linear output is clipped at 0, as a Dice overlap needs non-negative
    predictions; negative values carry no Dice gradient and are handled by AWing.
    """
    pred = pred.clamp(min=0)
    weight = 1.0 + DICE_W * target.amax(dim=1, keepdim=True)  # (B, 1, H, W), shared by all channels
    intersection = (pred * target * weight).sum(dim=(-2, -1))
    denominator = ((pred + target) * weight).sum(dim=(-2, -1))
    dice = (2. * intersection + smooth) / (denominator + smooth)
    return (1 - dice).mean()


def custom_loss(preds, target, alpha=ALPHA):
    """
    Combined landmark loss, summed over all stacks (intermediate supervision):
    alpha * weighted Dice + (1 - alpha) * Adaptive Wing, on the linear outputs.
    """
    wlm = AdapWingLoss.weight_map(target) if AWING_USE_WLM else None
    return sum(alpha * weighted_dice_loss(p, target) + (1 - alpha) * AdapWingLoss(p, target, wlm)
               for p in preds)


def _check_adaptive_wing_loss():
    """Verify continuity at theta, finiteness, and a non-zero gradient."""
    delta = torch.linspace(0.0, 1.0, 20001)
    for y_val in (0.0, 0.5, 1.0):
        y = torch.full_like(delta, y_val)
        loss = AdapWingLoss.loss_map(y - delta, y)
        assert torch.isfinite(loss).all(), f"non-finite Adaptive Wing loss at y={y_val}"
        step = (loss[1:] - loss[:-1]).abs().max().item()
        assert step < 0.01, (f"Adaptive Wing loss is discontinuous at y={y_val} "
                             f"(max step {step:.3f}); check the epsilon/omega term")

    pred = torch.full((1, 2, 8, 8), 0.1, requires_grad=True)
    target = torch.zeros(1, 2, 8, 8)
    target[:, :, 3:5, 3:5] = 1.0
    loss = custom_loss([pred], target)
    loss.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
    print(f"Loss check: Adaptive Wing is continuous at theta={AWING_THETA} and "
          f"differentiable (total |grad| = {pred.grad.abs().sum().item():.4f})")


_check_adaptive_wing_loss()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def local_soft_argmax(heatmaps, radius=SOFTARGMAX_RADIUS):
    """
    Sub-pixel peak location per channel: the integer argmax, refined by the
    centroid of the (non-negative) heatmap in a (2r+1)^2 window around it.

    Returns (B, K, 2) coordinates as (x, y) in pixels. Channels without
    positive mass in the window return NaN, so they count as failures.
    """
    B, K, H, W = heatmaps.shape
    flat = heatmaps.flatten(2)
    idx = flat.argmax(-1)
    offs = torch.arange(-radius, radius + 1, device=heatmaps.device)
    ys = (idx // W)[..., None] + offs  # (B, K, 2r+1)
    xs = (idx % W)[..., None] + offs
    valid = ((ys >= 0) & (ys < H))[..., :, None] & ((xs >= 0) & (xs < W))[..., None, :]
    lin = ys.clamp(0, H - 1)[..., :, None] * W + xs.clamp(0, W - 1)[..., None, :]
    win = flat.gather(-1, lin.flatten(2)).view_as(lin).clamp(min=0) * valid

    mass = win.sum((-2, -1))
    x = (win * xs[..., None, :]).sum((-2, -1)) / mass
    y = (win * ys[..., :, None]).sum((-2, -1)) / mass
    coords = torch.stack([x, y], -1)
    coords[mass <= 0] = float("nan")
    return coords


def landmark_errors(pred_heatmaps, coords):
    """
    Euclidean landmark error in pixels, (B, K). Landmarks missing from the
    annotation are NaN; a missing predicted peak is +inf (a failure, not a 0).
    """
    err = torch.linalg.norm(local_soft_argmax(pred_heatmaps) - coords, dim=-1)
    err[torch.isnan(err) & ~torch.isnan(coords[..., 0])] = float("inf")
    return err


def apply_albumentations_batch(batch_tensor, transform):
    """Apply an albumentations transform to each (1, H, W) map of a batch."""
    arr = batch_tensor.detach().cpu().numpy()
    out = np.stack([transform(image=a[0])["image"].reshape(a.shape[1:]) for a in arr])[:, None]
    return torch.from_numpy(out).to(batch_tensor)

# ============================================================================
# LOAD SEGMENTATION MODEL
# ============================================================================

print("\nLoading segmentation model...")

def build_segmentation_model(encoder_weights=None):
    """
    UNet++ with an EfficientNet-b0 encoder for single-channel (grayscale) input,
    identical to build_segmentation_model() in train_segment_model_local.py.
    encoder_weights=None here, because all weights come from SEGMENTATION_WEIGHTS.
    """
    return smp.UnetPlusPlus(
        encoder_name="efficientnet-b0",
        encoder_weights=encoder_weights,
        in_channels=1,
        classes=1,
    )


def get_segmentation_model(weights_path=SEGMENTATION_WEIGHTS):
    """
    Build the vein segmentation model and load its trained weights. It is a fixed
    input to the landmark pipeline: kept in eval mode and never trained here.
    """
    segmentation_model = build_segmentation_model().to(DEVICE)
    print(f"Loading segmentation weights from: {weights_path}")
    segmentation_model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    return segmentation_model.eval()


segmentation_model = get_segmentation_model(weights_path=SEGMENTATION_WEIGHTS)
print(f"Segmentation model loaded with {sum(p.numel() for p in segmentation_model.parameters())} parameters")

# Record which segmentation model fed this run; the MD5 matches the "weights_md5" metadata
# of the segmentation model artifact logged by train_segment_model_local.py
with open(SEGMENTATION_WEIGHTS, "rb") as f:
    wandb.config.update({"segmentation_weights_md5": hashlib.md5(f.read()).hexdigest()})


def segment(img, augment):
    """
    Predict the vein probability map with the frozen segmentation model and bring
    image and map to the landmark frame (IMAGE_HEIGHT x IMAGE_WIDTH).

    The segmentation model runs at SEG_HEIGHT x SEG_WIDTH, the size it was trained
    at, so veins have the width in pixels it has learned. The image itself is not
    masked by the vein map: it is already background-zeroed in the dataset, as at
    deployment. With augment=True (training only) the vein map is corrupted with
    segment_trans, so the model learns to tolerate segmentation errors.
    """
    # antialias=False matches the deployment resize (skimage, anti_aliasing=False)
    with torch.no_grad():
        veins = torch.sigmoid(segmentation_model(TF.resize(img, (SEG_HEIGHT, SEG_WIDTH), antialias=False)))
    size = (IMAGE_HEIGHT, IMAGE_WIDTH)
    veins = TF.resize(veins, size, antialias=False)
    if augment:
        veins = apply_albumentations_batch(veins, segment_trans)
    return TF.resize(img, size, antialias=False), veins


# Preview segmentation
if SHOW_PREVIEW or SAVE_PREVIEW:
    print("Generating segmentation preview...")
    img, _, _, _ = next(iter(train_dataloader))
    image, veins = [t.cpu().numpy() for t in segment(img.to(DEVICE), augment=True)]

    fig, axes = plt.subplots(1, 4, figsize=(15, 5))
    for i, ax in enumerate(axes.ravel()[:len(image)]):
        ax.imshow(image[i][0], cmap="Greys_r")
        ax.imshow(veins[i][0], cmap="Reds", alpha=0.5)
        ax.axis("off")

    plt.tight_layout()

    if SAVE_PREVIEW:
        preview_path = os.path.join(OUTPUT_DIR, f"landmark_preview_fold{FOLD}.png")
        plt.savefig(preview_path, dpi=150, bbox_inches='tight')
        print(f"Landmark preview saved to: {preview_path}")

    wandb.log({"preview/segmentation": wandb.Image(fig)})

    if SHOW_PREVIEW:
        plt.show()
    else:
        plt.close()

# ============================================================================
# CREATE LANDMARK MODEL
# ============================================================================

print("\nCreating landmark model...")

def load_warmstart_weights(model, weights_path):
    """
    Warm-start a model from a state_dict, skipping tensors whose shapes do
    not match the target model (adapted from predictor/landmark.py).

    Only the output heads (heads.*, merge_heatmaps.*) depend on N_LANDMARKS,
    so cross-family transfer loads everything except those.
    """
    state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model_dict = model.state_dict()
    filtered_dict = {k: v for k, v in state_dict.items()
                     if k in model_dict and v.shape == model_dict[k].shape}
    skipped = sorted(set(state_dict) - set(filtered_dict))

    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)
    print(f"Warm-start: loaded {len(filtered_dict)}/{len(model_dict)} tensors from {weights_path}")
    if skipped:
        print(f"Warm-start: skipped (shape mismatch or unknown key): {skipped}")


model = StackedHourglass(in_channels=1).to(DEVICE)

if RETRAIN:
    load_warmstart_weights(model, RETRAIN_WEIGHTS)

n_parameters = sum(p.numel() for p in model.parameters())
print(f"Model created with {n_parameters} parameters")
wandb.config.update({"n_parameters": n_parameters})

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
    total_loss = 0

    for img, y, coords, path in dataloader:
        img, y = img.to(DEVICE), y.to(DEVICE)
        image, veins = segment(img, augment=True)

        preds = model(image, veins)
        loss = custom_loss(preds, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()

    print(f"Training Epoch {epoch}: Loss: {total_loss / len(dataloader):.3f}")
    wandb.log({"epoch": epoch, "train/loss": total_loss / len(dataloader),
               "train/lr": optimizer.param_groups[0]["lr"]})
    scheduler.step()


def test_loop(dataloader, model, epoch):
    """
    Validation loop for one epoch: loss and Euclidean landmark error of the last stack,
    overall and per landmark. Returns the metrics.
    """
    model.eval()
    total_loss = 0
    errors = []

    with torch.no_grad():
        for img, y, coords, path in dataloader:
            img, y = img.to(DEVICE), y.to(DEVICE)
            image, veins = segment(img, augment=False)

            preds = model(image, veins)
            total_loss += custom_loss(preds, y).item()
            errors.append(landmark_errors(preds[-1].cpu(), coords))

    errors = torch.cat(errors)  # (N, K); NaN: landmark not annotated, inf: no predicted peak
    found = torch.isfinite(errors)
    metrics = {
        "test/loss": total_loss / len(dataloader),
        "test/error_mean_px": errors[found].mean().item(),
        "test/error_median_px": errors[found].median().item(),
        "test/failures": int(torch.isinf(errors).sum()),
        # Per-landmark error shows which landmarks limit the morphometric precision
        **{f"test/error_px_landmark_{k + 1:02d}": errors[found[:, k], k].mean().item()
           for k in range(N_LANDMARKS)},
    }

    print(f"Testing {epoch}: Loss: {metrics['test/loss']:.3f}, "
          f"Landmark error [px]: mean {metrics['test/error_mean_px']:.2f}, "
          f"median {metrics['test/error_median_px']:.2f}, failures {metrics['test/failures']}")
    print("-------------------")
    wandb.log({"epoch": epoch, **metrics})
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

model_path = os.path.join(OUTPUT_DIR, f"landmark_fold-{FOLD}_{EXPERIMENT}.pth")
torch.save(model, model_path)
print(f"Full model saved to: {model_path}")

weights_path = os.path.join(OUTPUT_DIR, f"landmark_weights_fold-{FOLD}_{EXPERIMENT}.pth")
torch.save(model.state_dict(), weights_path)
print(f"Model weights saved to: {weights_path}")

test_files_path = os.path.join(OUTPUT_DIR, f"test_files_fold-{FOLD}_{EXPERIMENT}.npy")
np.save(test_files_path, np.asarray([str(x) for x in test_path_list]))
print(f"Test file list saved to: {test_files_path}")

# Upload the weights and test file list as a versioned model artifact, with the final
# test metrics as metadata
if WANDB_LOG_MODEL:
    artifact = wandb.Artifact(f"landmark-{EXPERIMENT}-fold{FOLD}", type="model", metadata=metrics)
    artifact.add_file(weights_path)
    artifact.add_file(test_files_path)
    run.log_artifact(artifact)

wandb.finish()

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}\n")
