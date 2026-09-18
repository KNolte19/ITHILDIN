"""
ITHILDIN Landmark Model Training Script (Local Version)

This script trains a landmark detection model for wing analysis using a Hourglass network architecture.
It's designed to run locally with direct access to the training data in the repository.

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
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# ============================================================================
# ENVIRONMENT & DATA LOCATION
# THIS IS THE ONLY SECTION THAT DIFFERS BETWEEN THE LOCAL AND COLAB VERSION
# ============================================================================

EXPERIMENT = "data_psycho"  # Experiment name (should match data directory)
DATA_PATH = "./training/{}/".format(EXPERIMENT)  # Path to training data directory (relative to repo root)
OUTPUT_DIR = "./training/{}/".format(EXPERIMENT)  # Directory to save trained models
NUM_WORKERS = 0  # DataLoader workers (0 is safest on macOS/MPS)

# ============================================================================
# CONFIGURATION PARAMETERS - Modify these for your experiment
# ============================================================================

# Model Architecture Parameters
N_LANDMARKS = 12  # Number of landmarks to detect (must match the annotation CSV)
HG_BLOCKS = 4  # Number of Hourglass blocks

# Training Hyperparameters
LEARNING_RATE = 1e-4  # Initial learning rate
EPOCHS = 32  # Number of training epochs
BATCH_SIZE = 4  # Batch size for training
IMAGE_HEIGHT, IMAGE_WIDTH = 240, 480  # Input image dimensions

# Image Processing Settings
# Options for both settings: "Soft" (CLAHE clip 0.1), "Strong" (CLAHE clip 0.6),
# None (no CLAHE/median filtering, 3-channel colour image).
#
# CONTRAST is the image the landmark model itself sees. Deployment always feeds
# the landmark model a "Soft" image, so leave this at "Soft".
CONTRAST = None

# Loss Function Parameters
ALPHA = 0.5  # Weight balance: ALPHA * focal loss + (1 - ALPHA) * Adaptive Wing loss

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
# The frozen segmentation model provides the wing mask channel; train it first
# with train_segment_model or point this at existing family weights.
SEGMENTATION_WEIGHTS = os.path.join(DATA_PATH, "segmentation_weights_fold-0.pth")

# Transfer Learning Settings
RETRAIN = True  # True: warm-start the Hourglass from RETRAIN_WEIGHTS.
                 # False: train from random initialization.
# Weights trained on another insect family can be used as well: layers whose
# shapes do not match (i.e. the output head when N_LANDMARKS differs) are
# skipped automatically.
RETRAIN_WEIGHTS = "./training/models_mosquito/mosquito_landmark_weights_fold-1.pth"  

# Visualization Settings
SHOW_PREVIEW = True  # Set to True to display training data preview
SAVE_PREVIEW = True  # Set to True to save preview images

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
print(f"Contrast: {CONTRAST} (landmark)")
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")
print(f"Learning Rate: {LEARNING_RATE}")
print(f"Fold: {FOLD} (of {K_FOLDS} folds, 0-indexed)")
print(f"Loss: {ALPHA} * focal + {1 - ALPHA} * AdaptiveWing "
      f"(WLM {'on, W=' + str(AWING_W) if AWING_USE_WLM else 'off'})")
print(f"Retrain from existing weights: {RETRAIN}")
print(f"Output Directory: {OUTPUT_DIR}")
print(f"{'='*60}\n")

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

# ============================================================================
# SPLIT DATA INTO FOLDS
# ============================================================================

print(f"\nSplitting data into {K_FOLDS} folds...")

# Create KFold splitter
kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

# Generate all fold splits
splits = list(kf.split(np.arange(len(file_list))))

# Select the specified fold
train_idx, test_idx = splits[FOLD]

train_file_list = file_list[train_idx]
test_file_list = file_list[test_idx]

train_label_list = heatmap_list[train_idx]
test_label_list = heatmap_list[test_idx]

train_path_list = path_list[train_idx]
test_path_list = path_list[test_idx]

print(f"Training samples: {len(train_file_list)}")
print(f"Testing samples: {len(test_file_list)}")

# ============================================================================
# DATASET CLASS
# ============================================================================

class CustomDataset(Dataset):
    """
    Custom Dataset for landmark detection training.
    
    Expected inputs:
    - file_image: array-like of shape (N, H, W, C) with values in [0, 255]
    - file_heatmap: array-like of shape (N, H, W, K) with heatmap values
    - file_path: array-like of shape (N,) with image paths
    - augment_transforms: torchvision transforms for augmentation
    - augment_bool: whether to apply augmentations
    """
    def __init__(self, file_image, file_heatmap, file_path, augment_transforms, augment_bool=False):
        self.input_img = file_image
        self.heatmap = file_heatmap
        self.path = file_path
        self.augment_transforms = augment_transforms
        self.augment_bool = augment_bool

    def __len__(self):
        return len(self.input_img)

    def minmax_scale_per_layer(self, tensor):
        """Scale each channel independently to [0, 1]."""
        if tensor.dim() != 3:
            raise ValueError("minmax_scale_per_layer expects a tensor with shape (C, H, W)")
        C = tensor.shape[0]
        scaled = torch.zeros_like(tensor)
        for c in range(C):
            channel = tensor[c]
            min_val = float(channel.min())
            max_val = float(channel.max())
            if max_val > min_val:
                scaled[c] = (channel - min_val) / (max_val - min_val)
            else:
                scaled[c] = torch.zeros_like(channel)
        return scaled

    def contrast_transform(self, image, contrast):
        """
        Apply the given contrast enhancement.

        Mirrors CLAHE() / transform_image() in transform/image_processing.py:
        - "Soft": grayscale + CLAHE (clip_limit=0.1, nbins=128) + median filter
        - "Strong": grayscale + CLAHE (clip_limit=0.6, nbins=48) + median filter
        - None: no processing, the image stays a 3-channel colour image

        Returns a (H, W) grayscale tensor, or the (3, H, W) input for None.
        """
        
        # Reduce dimension
        image = torch.mean(image, dim=0).numpy()

        # Apply CLAHE
        if contrast == "Soft" or contrast==None:
            clahe_image = ski.exposure.equalize_adapthist(image, clip_limit=0.1, nbins=128)
        elif contrast == "Strong":
            clahe_image = ski.exposure.equalize_adapthist(image, clip_limit=0.6, nbins=48)
        else:
            raise ValueError("Invalid contrast option. Must be None, 'Soft', or 'Strong'.")

        if contrast is None:
            return torch.tensor(clahe_image, dtype=torch.float32)

        # Use median filter to reduce noise
        clahe_image = ski.filters.median(clahe_image, ski.morphology.disk(2))

        return torch.tensor(clahe_image, dtype=torch.float32)

    def apply_contrast_and_mask(self, image, contrast, mask):
        """Apply contrast enhancement and zero everything outside the wing mask."""
        result = self.contrast_transform(image, contrast)
        result[~mask] = 0.0
        return result.unsqueeze(0)  # (1, H, W) grayscale

    def geo_transforms(self, image: torch.Tensor, heatmap: torch.Tensor, mask: torch.Tensor):
        # Random rotation angle between -5 and 5 degrees
        angle = float(torch.empty(1).uniform_(-5, 5).item())

        # Rotate image and heatmap with bilinear interpolation
        image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR, expand=False)
        heatmap = TF.rotate(heatmap, angle, interpolation=TF.InterpolationMode.BILINEAR, expand=False)

        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST, expand=False)

        # Random horizontal flip with 50% prob for all tensors
        if torch.rand(1).item() > 0.5:
            image = TF.hflip(image)
            heatmap = TF.hflip(heatmap)
            mask = TF.hflip(mask)

        return image, heatmap, mask

    def __getitem__(self, idx):
        # Load Data from numpy-like arrays and convert immediately to torch tensors in C,H,W layout
        # Assumes stored arrays are (H, W, C)
        img_np = self.input_img[idx].astype(np.float32)
        heat_np = self.heatmap[idx].astype(np.float32)
        path = self.path[idx]

        # Use floating point torch tensors, channel-first
        image = torch.from_numpy(img_np).permute(2, 0, 1).float().div(255.0)  # (C, H, W)
        heatmap = torch.from_numpy(heat_np).permute(2, 0, 1).float().div(255.0)  # (K, H, W)

        # Foreground mask determined from first image channel
        mask = (image[0] != 0)  # (H, W) boolean
        mask_tensor = mask.float().unsqueeze(0)  # (1, H, W)

        # Augment Data (geometric + optional extra augment)
        if self.augment_bool:
            # Apply the same geometric transform to image, heatmap, and mask
            image, heatmap, mask_tensor = self.geo_transforms(image, heatmap, mask_tensor)
            image = self.augment_transforms(image)

        # mask_tensor is (1, H, W) float -> threshold/round to boolean
        mask = mask_tensor.squeeze(0).round().bool()  # (H, W)

        # Generate Loss weights: sum spatially across all heatmap channels, then repeat per-channel
        summed = heatmap.sum(dim=0, keepdim=False)  # (H, W)
        weight = summed.unsqueeze(0).repeat(heatmap.shape[0], 1, 1)  # (K, H, W)

        # Smooth Landmarks and weights with gaussian blur
        # gaussian_blur accepts (C,H,W) tensors
        heatmap = TF.gaussian_blur(heatmap, kernel_size=(7, 7), sigma=(2,))
        weight = TF.gaussian_blur(weight, kernel_size=(7, 7), sigma=(2,))

        # Contrast enhancement, then zero the background (as transform_image does).
        # The landmark model and the frozen segmentation model can use different
        # contrasts, mirroring deployment; when they match, do the work once.
        image = torch.clamp(image, min=0.0, max=1.0)
        image_out = self.apply_contrast_and_mask(image, CONTRAST, mask)
        image_seg = self.apply_contrast_and_mask(image, CONTRAST, mask)

        # Normalize heatmap and weight per-channel
        heatmap = self.minmax_scale_per_layer(heatmap)
        weight = self.minmax_scale_per_layer(weight)

        # Final clamps
        heatmap = torch.clamp(heatmap, min=0.0, max=1.0)
        weight = torch.clamp(weight, min=0.0, max=1.0)

        return (image_out, image_seg, heatmap, weight, path)

# ============================================================================
# DATA AUGMENTATION
# ============================================================================

augment_transforms = transforms.Compose([
    v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    v2.GaussianBlur(kernel_size=3, sigma=(0.75, 1.25)),
    v2.RandomPosterize(bits=8, p=0.1),
    v2.RandomAutocontrast(p=0.2),
    v2.RandomAdjustSharpness(sharpness_factor=1.5, p=0.2),
    v2.RandomGrayscale(p=0.2),
])

segment_trans = A.Compose([
    A.PixelDropout(dropout_prob=0.1, p=0.5),
    A.CoarseDropout(p=1, num_holes_range=(3, 15),hole_height_range=(5, 25), hole_width_range=(5, 25)),
    A.Morphological(scale=(1, 3), operation="dilation", p=0.5),
    A.Morphological(scale=(1, 3), operation="erosion", p=0.5),
    A.MedianBlur((3, 5), p=0.75),
])

# ============================================================================
# CREATE DATASETS AND DATALOADERS
# ============================================================================

print("\nCreating datasets and dataloaders...")

# Create datasets
train_dataset = CustomDataset(
    file_image=train_file_list,
    file_heatmap=train_label_list,
    file_path=train_path_list,
    augment_transforms=augment_transforms,
    augment_bool=True
)

test_dataset = CustomDataset(
    file_image=test_file_list,
    file_heatmap=test_label_list,
    file_path=test_path_list,
    augment_transforms=None,
    augment_bool=False
)

# Create dataloaders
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
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    ax = axes.ravel()

    image_batch, image_seg_batch, heatmap_batch, weight_batch, path_batch = next(iter(train_dataloader))

    # Diagnostic: Adaptive Wing keys on the target intensity through the exponent
    # (alpha - y), so the target peak has to be graded rather than flat. A plateau
    # also makes peak_local_max ambiguous in landmark_pred_dist().
    peak_px = [int((c >= 0.99 * c.max()).sum()) for c in heatmap_batch[0]]
    print(f"Target heatmap check: pixels at >=99% of channel max -> "
          f"min {min(peak_px)}, median {int(np.median(peak_px))}, max {max(peak_px)}")
    if np.median(peak_px) > 4:
        print("  WARNING: the targets have a flat top. TF.gaussian_blur(kernel_size=(7, 7), "
              "sigma=(13.0,)) is a 7x7 box filter in practice (centre/corner weight ratio "
              "1.06), not a Gaussian. Reduce sigma to about 2.0 for a graded peak.")

    for i in range(4):
        image = image_batch.numpy()[i][0]
        image = ski.transform.resize(image, (IMAGE_HEIGHT, IMAGE_WIDTH), anti_aliasing=False, order=1)
        heatmap = np.sum(heatmap_batch.numpy()[i], axis=0)

        ax[i].imshow(image, cmap='gray')
        ax[i].imshow(heatmap, cmap='Blues', alpha=0.5)
        ax[i].axis('off')

    plt.tight_layout()
    
    if SAVE_PREVIEW:
        preview_path = os.path.join(OUTPUT_DIR, f"landmark_training_preview_fold{FOLD}.png")
        plt.savefig(preview_path, dpi=150, bbox_inches='tight')
        print(f"Preview saved to: {preview_path}")
    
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
        # Add 2 to in_channels to account for x and y coordinate channels
        self.conv = nn.Conv2d(in_channels + 2, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        device = x.device

        # Generate x and y coordinate grids normalized to [-1, 1]
        yy_channel, xx_channel = torch.meshgrid(
            torch.linspace(-1, 1, height, device=device),
            torch.linspace(-1, 1, width, device=device),
            indexing="ij"
        )

        # Expand to batch size
        xx_channel = xx_channel.unsqueeze(0).expand(batch_size, 1, height, width)
        yy_channel = yy_channel.unsqueeze(0).expand(batch_size, 1, height, width)

        # Concatenate coordinate channels to input
        coord_channels = torch.cat([xx_channel, yy_channel], dim=1)
        x = torch.cat([x, coord_channels], dim=1)

        return self.conv(x)


class ConvBlock(nn.Module):
    """A basic convolutional block: Conv2d -> GroupNorm -> LeakyReLU."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.GroupNorm(num_groups=8, num_channels=out_channels)
        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Hourglass(nn.Module):
    """
    Hourglass network for landmark localization,
    enhanced with CoordConv and segmentation map conditioning.
    """
    def __init__(self, in_channels, num_blocks=4, intermediate_channels=64, output_channels=N_LANDMARKS):
        super(Hourglass, self).__init__()
        self.num_blocks = num_blocks

        # Downsampling path
        self.coord_convs = nn.ModuleList()
        self.down_blocks = nn.ModuleList()

        for i in range(num_blocks):
            input_ch = in_channels if i == 0 else intermediate_channels
            # +1 to input for segmentation map
            self.coord_convs.append(CoordConv(input_ch + 1, intermediate_channels))
            self.down_blocks.append(ConvBlock(intermediate_channels, intermediate_channels))

        # Bottleneck block
        self.bottleneck = ConvBlock(intermediate_channels, intermediate_channels)

        # Upsampling path
        self.up_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.up_blocks.append(ConvBlock(intermediate_channels, intermediate_channels))

        # Final output block
        self.output_block = nn.Sequential(
            ConvBlock(intermediate_channels, intermediate_channels),
            nn.Conv2d(intermediate_channels, output_channels, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, image, segmentation):
        """
        Forward pass for the hourglass model.
        
        Args:
            image: Input image tensor of shape (B, C, H, W)
            segmentation: Segmentation map of shape (B, 1, H, W)
            
        Returns:
            Output heatmaps for landmarks of shape (B, output_channels, H, W)
        """
        x = torch.cat([image, segmentation], dim=1)

        skip_connections = []

        # Downsampling with CoordConv + ConvBlock + MaxPool
        for i in range(self.num_blocks):
            x = self.coord_convs[i](x)
            x = self.down_blocks[i](x)
            skip_connections.append(x)
            x = F.max_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)

            # Resize segmentation and concatenate again
            if i < self.num_blocks - 1:
                segmentation = F.interpolate(segmentation, size=x.shape[2:], mode='nearest')
                x = torch.cat([x, segmentation], dim=1)

        # Bottleneck processing
        x = self.bottleneck(x)

        # Upsampling with skip connections
        for i, up in enumerate(self.up_blocks):
            x = F.interpolate(x, size=skip_connections[-(i + 1)].shape[2:], mode='nearest')
            x = x + skip_connections[-(i + 1)]
            x = up(x)

        # Final output
        x = self.output_block(x)

        return x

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

    Two deviations from the widely circulated third-party implementation
    (elliottzheng/AdaptiveWingLoss) are corrected here. The official repository
    (protossw512/AdaptiveWingLoss) only ships evaluation code, not the loss.

    1. The logarithmic branch divides the error by EPSILON, not by OMEGA. Dividing
       by omega while deriving A and C from epsilon breaks the continuity
       construction: the loss jumps by a factor of ~230 across theta at y = 0, and
       the sub-threshold branch is suppressed by roughly two orders of magnitude,
       which is where nearly all pixels sit after the first epochs.
    2. The loss is evaluated elementwise instead of on boolean-masked vectors, so
       the Weighted Loss Map of Sec. 4.5 can be applied per pixel.

    Requires targets in [0, 1]; AWING_ALPHA must exceed the largest target value.
    """

    def __init__(self, omega=AWING_OMEGA, theta=AWING_THETA, epsilon=AWING_EPSILON,
                 alpha=AWING_ALPHA, W=AWING_W, wlm_threshold=AWING_WLM_THRESHOLD):
        super(AdaptiveWingLoss, self).__init__()
        self.omega = omega                  # Scaling parameter for the logarithmic term
        self.theta = theta                  # Threshold between the log and linear regime
        self.epsilon = epsilon              # Curvature of the logarithmic term
        self.alpha = alpha                  # Exponent controlling sensitivity to the target value
        self.W = W                          # Weight of the loss map
        self.wlm_threshold = wlm_threshold  # Threshold defining the loss map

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
        Weighted Loss Map M (Wang et al. 2019, Sec. 4.5).

        M is 1 wherever a 3x3 grey dilation of the ground truth heatmap exceeds
        the threshold, and 0 elsewhere. max_pool2d with kernel 3, stride 1 and
        padding 1 is exactly a 3x3 grey dilation. The map is computed per channel,
        so each landmark channel is weighted on its own neighbourhood only.
        """
        dilated = F.max_pool2d(target, kernel_size=3, stride=1, padding=1)
        return (dilated > self.wlm_threshold).float()

    def forward(self, pred, target, mask=None):
        """
        Args:
            pred: Predicted heatmaps (B, C, H, W), in [0, 1]
            target: Target heatmaps (B, C, H, W), in [0, 1]
            mask: Optional loss map M (B, C, H, W). Pass None for the unweighted loss.
        """
        loss = self.loss_map(pred, target)

        # Weighted Loss Map: loss * (W * M + 1)
        if mask is not None:
            loss = loss * (self.W * mask + 1.0)

        return loss.mean()


AdapWingLoss = AdaptiveWingLoss()


def weighted_focal_loss(pred, target, weight, gamma=2, alpha=0.25, smooth=1e-6):
    """
    Focal loss based on a weighted Dice coefficient per heatmap channel.

    The spatial axes are reduced with dim=(-2, -1) so the Dice is computed per
    channel for both (C, H, W) and (B, C, H, W) inputs. The previous dim=[1, 2]
    reduced (C, H) on the batched tensors that custom_loss actually passes,
    producing one Dice per image column rather than per landmark channel.
    """
    # Compute per-channel weighted sums over the spatial axes
    intersection = (pred * target * weight).sum(dim=(-2, -1))
    weighted_pred_sum = (pred * weight).sum(dim=(-2, -1))
    weighted_target_sum = (target * weight).sum(dim=(-2, -1))

    # Compute a weighted Dice coefficient per channel
    dice = (2. * intersection + smooth) / (weighted_pred_sum + weighted_target_sum + smooth)

    # Now compute the focal loss based on the dice coefficient
    loss = -alpha * (1 - dice) ** gamma * torch.log(dice)

    # Return the average loss over channels
    return loss.mean()


def custom_loss(pred, target, weight, alpha=ALPHA):
    """
    Combined landmark loss: alpha * focal + (1 - alpha) * Adaptive Wing.

    The two terms use different weightings on purpose. The focal term keeps the
    dataset's `weight` map (the summed heatmap over all channels). The Adaptive
    Wing term uses the paper's per-channel loss map, derived from the target
    inside the loss, so a landmark channel is not up-weighted at the locations of
    the other eleven landmarks.
    """
    # Apply non-linear activation to the prediction.
    # Adaptive Wing assumes predictions on the same [0, 1] scale as the target.
    pred = torch.sigmoid(pred)

    # Calculate Adaptive Wing Loss, with the Weighted Loss Map
    wlm = AdapWingLoss.weight_map(target) if AWING_USE_WLM else None
    WingLoss = AdapWingLoss(pred, target, wlm)

    # Calculate Focal Loss
    FocalLoss = weighted_focal_loss(pred, target, weight)

    # Combine the losses
    return alpha * FocalLoss + (1 - alpha) * WingLoss


# ----------------------------------------------------------------------------
# Loss sanity checks
#
# The previous implementation was discontinuous at theta and suppressed the
# sub-threshold regime. These checks fail loudly if either returns.
# ----------------------------------------------------------------------------

def _check_adaptive_wing_loss():
    """Verify continuity at theta, finiteness, and a non-zero gradient."""
    delta = torch.linspace(0.0, 1.0, 20001)
    for y_val in (0.0, 0.5, 1.0):
        y = torch.full_like(delta, y_val)
        loss = AdapWingLoss.loss_map(y - delta, y)      # prediction below target by delta
        assert torch.isfinite(loss).all(), f"non-finite Adaptive Wing loss at y={y_val}"
        step = (loss[1:] - loss[:-1]).abs().max().item()
        assert step < 0.01, (f"Adaptive Wing loss is discontinuous at y={y_val} "
                             f"(max step {step:.3f}); check the epsilon/omega term")

    # Gradient must survive to the logits
    logits = torch.zeros(1, 2, 8, 8, requires_grad=True)
    target = torch.zeros(1, 2, 8, 8)
    target[:, :, 3:5, 3:5] = 1.0
    weight = target.clone()
    loss = custom_loss(logits, target, weight)
    assert loss.requires_grad, "custom_loss is detached from the graph"
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    print(f"Loss check: Adaptive Wing is continuous at theta={AWING_THETA} and "
          f"differentiable (total |grad| = {logits.grad.abs().sum().item():.4f})")


_check_adaptive_wing_loss()

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def landmark_pred_dist(prediction, target, get_landmarks=False):
    """Calculate mean distance between predicted and target landmarks."""
    batch_size = prediction.shape[0]

    # Apply sigmoid to prediction
    prediction = torch.sigmoid(prediction)

    # Transform to numpy arrays
    prediction = prediction.cpu().detach().numpy()
    target = target.cpu().detach().numpy()

    coord_prediction = np.zeros((batch_size, N_LANDMARKS, 2))
    coord_target = np.zeros((batch_size, N_LANDMARKS, 2))

    # Find heatmap peaks
    for j in range(batch_size):
        for i in range(N_LANDMARKS):
            try:
                coord_prediction[j, i] = ski.feature.peak_local_max(
                    prediction[j, i],
                    min_distance=100,
                    num_peaks=1,
                    exclude_border=False
                )[0] / np.array([IMAGE_HEIGHT, IMAGE_WIDTH])

                coord_target[j, i] = ski.feature.peak_local_max(
                    target[j, i],
                    min_distance=100,
                    num_peaks=1,
                    exclude_border=False
                )[0] / np.array([IMAGE_HEIGHT, IMAGE_WIDTH])

            except Exception:
                coord_prediction[j, i] = [0, 0]
                coord_target[j, i] = [0, 0]

    # Calculate mean distance
    distances = np.linalg.norm(coord_prediction - coord_target, axis=2)
    mean_distance = np.mean(distances, axis=1)

    if get_landmarks:
        return mean_distance, coord_prediction, coord_target
    else:
        return mean_distance


def apply_albumentations_batch_simple(batch_tensor: torch.Tensor, transform):
    """Apply albumentations transform to a batch of images."""
    device = batch_tensor.device
    dtype = batch_tensor.dtype

    arr = batch_tensor.detach().cpu().numpy()
    B, C, H, W = arr.shape
    assert C == 1, "This wrapper expects single-channel inputs (C=1)"

    out_list = []
    for i in range(B):
        img_hw = arr[i, 0]
        augmented = transform(image=img_hw)
        aug_img = augmented["image"]

        if isinstance(aug_img, torch.Tensor):
            aug_img = aug_img.detach().cpu().numpy()

        if aug_img.ndim == 3:
            if aug_img.shape[2] == 1:
                aug_img = np.squeeze(aug_img, axis=2)
            else:
                if aug_img.shape[0] == 1:
                    aug_img = np.squeeze(aug_img, axis=0)
                else:
                    aug_img = aug_img[..., 0]

        out_list.append(aug_img.astype(arr.dtype))

    stacked = np.stack(out_list, axis=0)
    stacked = np.expand_dims(stacked, axis=1)
    return torch.from_numpy(stacked).to(device=device, dtype=dtype)


# ============================================================================
# LOAD SEGMENTATION MODEL
# ============================================================================

print("\nLoading segmentation model...")

class AddCoords(nn.Module):
    """
    A layer that appends normalized x and y coordinate channels (and optionally a radial channel)
    to the input tensor for CoordConv operations.
    """
    def __init__(self, with_r=False):
        """
        Args:
            with_r (bool): Whether to include a radial distance channel sqrt(x^2 + y^2).
        """
        super(AddCoords, self).__init__()
        self.with_r = with_r

    def forward(self, input_tensor):
        """
        Args:
            input_tensor (Tensor): Input of shape (B, C, H, W)

        Returns:
            Tensor: Output tensor with added coordinate channels.
        """
        batch_size, _, height, width = input_tensor.size()

        # Generate normalized x and y coordinates in range [-1, 1]
        xx_channel = torch.arange(width).repeat(1, height, 1)
        yy_channel = torch.arange(height).repeat(1, width, 1).transpose(1, 2)

        xx_channel = xx_channel.float() / (width - 1)
        yy_channel = yy_channel.float() / (height - 1)

        xx_channel = xx_channel * 2 - 1  # Normalize to [-1, 1]
        yy_channel = yy_channel * 2 - 1

        # Expand to batch size and add channel dimension
        xx_channel = xx_channel.repeat(batch_size, 1, 1, 1).to(input_tensor.device)
        yy_channel = yy_channel.repeat(batch_size, 1, 1, 1).to(input_tensor.device)

        # Concatenate coordinates with input
        coords = torch.cat([input_tensor, xx_channel, yy_channel], dim=1)

        # Optionally add radial distance channel
        if self.with_r:
            rr = torch.sqrt(xx_channel ** 2 + yy_channel ** 2)
            coords = torch.cat([coords, rr], dim=1)

        return coords


class CoordConvUnet(nn.Module):
    """
    A wrapper around a segmentation model that adds CoordConv channels to the input.
    """
    def __init__(self, base_model):
        """
        Args:
            base_model (nn.Module): A segmentation model (e.g., Unet++) with in_channels=3.
        """
        super().__init__()
        self.addcoords = AddCoords(with_r=False)
        self.base_model = base_model

    def forward(self, x):
        """
        Args:
            x (Tensor): Input tensor of shape (B, 1, H, W) — original image.

        Returns:
            Tensor: Segmentation output from base model.
        """
        x = self.addcoords(x)  # Add x and y coord channels to input
        return self.base_model(x)


def get_segmentation_model(weights_path=SEGMENTATION_WEIGHTS):
    """
    Instantiates the CoordConv-enhanced Unet++ segmentation model and loads
    the trained weights. The segmentation model is a fixed input to the
    landmark pipeline: it is kept in eval mode and never trained here.

    Returns:
        nn.Module: Fully constructed segmentation model.
    """
    # Create the base Unet++ model with EfficientNet-b0 encoder
    base_model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels=1 + 2,  # image channels + 2 coord channels
        classes=1       # Binary segmentation output
    )

    # Wrap with CoordConv layer
    segmentation_model = CoordConvUnet(base_model).to(DEVICE)

    # Load trained segmentation weights (state_dict)
    print(f"Loading segmentation weights from: {weights_path}")
    segmentation_model.load_state_dict(
        torch.load(weights_path, map_location=DEVICE, weights_only=True)
    )

    return segmentation_model

segmentation_model = get_segmentation_model(weights_path=SEGMENTATION_WEIGHTS)
print(f"Segmentation model loaded with {sum(p.numel() for p in segmentation_model.parameters())} parameters")

segmentation_model.eval()

# Preview segmentation
if SHOW_PREVIEW or SAVE_PREVIEW:
    print("Generating segmentation preview...")
    with torch.no_grad():
        img, img_seg, y, weight, path = next(iter(train_dataloader))
        img = img.to(DEVICE)
        img_seg = img_seg.to(DEVICE)

        # Segmentation prediction
        segment = segmentation_model(img_seg)
        segment = torch.sigmoid(segment)

        # Apply albumentations
        segment_aug = apply_albumentations_batch_simple(segment, segment_trans)

        # Resize
        # antialias=False matches the deployment resize (skimage, anti_aliasing=False)
        image_imgsize = TF.resize(img, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=False)
        segment_imgsize = TF.resize(segment_aug, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=False)

    segmentation = segment_imgsize.cpu().detach().numpy()
    image = image_imgsize.cpu().detach().numpy()

    fig, ax = plt.subplots(1, 4, figsize=(15, 5))

    for i in range(4):
        ax[i].imshow(image[i][0], cmap="Greys_r")
        ax[i].imshow(segmentation[i][0], cmap="Reds", alpha=0.5)
        ax[i].axis("off")

    plt.tight_layout()
    
    if SAVE_PREVIEW:
        preview_path = os.path.join(OUTPUT_DIR, f"landmark_preview_fold{FOLD}.png")
        plt.savefig(preview_path, dpi=150, bbox_inches='tight')
        print(f"Landmark preview saved to: {preview_path}")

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

    All landmark models share the same Hourglass backbone; only the output
    head (output_block.1.*) differs when N_LANDMARKS differs between
    families, so cross-family transfer loads everything except that head.
    """
    state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=True)
    model_dict = model.state_dict()

    # Keep every tensor whose shape matches the target model
    filtered_dict = {
        k: v for k, v in state_dict.items()
        if k in model_dict and v.shape == model_dict[k].shape
    }
    skipped = sorted(set(state_dict) - set(filtered_dict))

    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)
    print(f"Warm-start: loaded {len(filtered_dict)}/{len(state_dict)} tensors from {weights_path}")
    if skipped:
        print(f"Warm-start: skipped (shape mismatch or unknown key): {skipped}")


model = Hourglass(
    in_channels=1,
    num_blocks=HG_BLOCKS,
    intermediate_channels=64,
    output_channels=N_LANDMARKS
).to(DEVICE)

if RETRAIN:
    load_warmstart_weights(model, RETRAIN_WEIGHTS)

print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

# ============================================================================
# TRAINING SETUP
# ============================================================================

def lr_lambda(current_epoch):
    """Learning rate schedule with warmup and cosine decay."""
    if current_epoch < WARMUP_EPOCHS:
        # Linear warm-up
        return WARMUP_FACTOR + (1 - WARMUP_FACTOR) * (current_epoch / WARMUP_EPOCHS)
    else:
        # Cosine decay (max() guards against division by zero when EPOCHS == WARMUP_EPOCHS)
        progress = (current_epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
        return 0.5 * (1 + math.cos(math.pi * progress))


# Define optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# Create scheduler
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_loop(dataloader, model, epoch):
    """Training loop for one epoch."""
    model.train()
    total_loss = 0
    total_IoU = 0
    total_batches = len(dataloader)

    for batch, (img, img_seg, y, weight, path) in enumerate(dataloader):
        # Move to device
        img = img.to(DEVICE)
        img_seg = img_seg.to(DEVICE)
        y = y.to(DEVICE)
        weight = weight.to(DEVICE)

        # Segmentation prediction (frozen model, no gradients needed)
        with torch.no_grad():
            segment = segmentation_model(img_seg)
            segment = torch.sigmoid(segment)

        # Apply albumentations
        segment_aug = apply_albumentations_batch_simple(segment, segment_trans)

        # Resize
        # antialias=False matches the deployment resize (skimage, anti_aliasing=False)
        image_imgsize = TF.resize(img, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=False)
        segment_imgsize = TF.resize(segment_aug, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=False)

        # Landmark prediction
        pred = model(image_imgsize, segment_imgsize)
        loss = custom_loss(pred, y, weight, alpha=ALPHA)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Calculate metrics
        pred_sigmoid = torch.sigmoid(pred)

        total_loss += loss.item()
        tp, fp, fn, tn = smp.metrics.get_stats(pred_sigmoid > 0.5, y > 0.5, mode='binary')
        total_IoU += smp.metrics.iou_score(tp, fp, fn, tn).mean()

    # Average metrics
    avg_loss = total_loss / total_batches
    avg_iou = total_IoU / total_batches

    print(f"Training Epoch {epoch}: Loss: {avg_loss:.3f}, IoU: {avg_iou:.3f}")

    scheduler.step()


def test_loop(dataloader, model, epoch):
    """Validation loop for one epoch."""
    model.eval()
    total_loss = 0
    total_IoU = 0
    total_dist = 0
    total_batches = len(dataloader)

    with torch.no_grad():
        for batch, (img, img_seg, y, weight, path) in enumerate(dataloader):
            # Move to device
            img = img.to(DEVICE)
            img_seg = img_seg.to(DEVICE)
            y = y.to(DEVICE)
            weight = weight.to(DEVICE)

            # Segmentation prediction
            segment = segmentation_model(img_seg)
            segment = torch.sigmoid(segment)

            # Apply albumentations
            segment_aug = apply_albumentations_batch_simple(segment, segment_trans)

            # Resize
            # antialias=False matches the deployment resize (skimage, anti_aliasing=False)
            image_imgsize = TF.resize(img, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=False)
            segment_imgsize = TF.resize(segment_aug, (IMAGE_HEIGHT, IMAGE_WIDTH), antialias=False)

            # Landmark prediction
            pred = model(image_imgsize, segment_imgsize)
            loss = custom_loss(pred, y, weight, alpha=ALPHA)

            # Calculate metrics
            pred_sigmoid = torch.sigmoid(pred)

            total_loss += loss.item()
            tp, fp, fn, tn = smp.metrics.get_stats(pred_sigmoid > 0.5, y > 0.5, mode='binary')
            total_IoU += smp.metrics.iou_score(tp, fp, fn, tn).mean()
            total_dist += landmark_pred_dist(pred, y).mean()

    # Average metrics
    avg_loss = total_loss / total_batches
    avg_iou = total_IoU / total_batches
    avg_dist = total_dist / total_batches

    print(f"Testing {epoch}: Loss: {avg_loss:.3f}, IoU: {avg_iou:.3f}", f"Pixel Dist: {avg_dist:.3f}")
    print("-------------------")


# ============================================================================
# TRAINING
# ============================================================================

print(f"\n{'='*60}")
print("STARTING TRAINING")
print(f"{'='*60}\n")

for t in range(EPOCHS):
    train_loop(train_dataloader, model, t)
    test_loop(test_dataloader, model, t)

# ============================================================================
# SAVE MODEL
# ============================================================================

print(f"\n{'='*60}")
print("SAVING MODEL")
print(f"{'='*60}\n")

# Save full model
model_path = os.path.join(OUTPUT_DIR, f"landmark_fold-{FOLD}_{EXPERIMENT}.pth")
torch.save(model, model_path)
print(f"Full model saved to: {model_path}")

# Save model weights
weights_path = os.path.join(OUTPUT_DIR, f"landmark_weights_fold-{FOLD}_{EXPERIMENT}.pth")
torch.save(model.state_dict(), weights_path)
print(f"Model weights saved to: {weights_path}")

# Save test file list
test_files_path = os.path.join(OUTPUT_DIR, f"test_files_fold-{FOLD}_{EXPERIMENT}.npy")
np.save(test_files_path, np.asarray([str(x) for x in test_path_list]))
print(f"Test file list saved to: {test_files_path}")

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}\n")
