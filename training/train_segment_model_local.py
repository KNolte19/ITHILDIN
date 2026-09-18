"""
ITHILDIN Segmentation Model Training Script (Local Version)

This script trains a wing segmentation model using UNet++ architecture with EfficientNet-b0 encoder.
It's designed to run locally with direct access to the training data in the repository.

For Colab version with Google Drive integration, use train_segment_model_colab.ipynb instead.

Author: Kristopher Nolte
"""

import os
import torch
import math
import json
import numpy as np
import matplotlib.pyplot as plt
import skimage as ski
import torchvision.transforms as transforms
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from skimage.morphology import skeletonize, dilation, diamond
from sklearn.model_selection import KFold
import torch.nn as nn

# ============================================================================
# ENVIRONMENT & DATA LOCATION
# THIS IS THE ONLY SECTION THAT DIFFERS BETWEEN THE LOCAL AND COLAB VERSION
# ============================================================================

EXPERIMENT = "data_psycho"  # Your experiment name (should match data directory)
DATA_PATH = "./training/{}/".format(EXPERIMENT)  # Path to training data directory (relative to repo root)
OUTPUT_DIR = "./training/{}/".format(EXPERIMENT)  # Directory to save trained models
NUM_WORKERS = 0  # DataLoader workers (0 is safest on macOS/MPS).
                 # The tubed skeleton is computed per sample on the CPU inside the
                 # dataset. With 0 workers that cost sits in the training loop; a
                 # value of 2-4 hides it behind the GPU step where the platform allows it.

# ============================================================================
# CONFIGURATION PARAMETERS - Modify these for your experiment
# ============================================================================

# Training Hyperparameters
LEARNING_RATE = 1e-4  # Initial learning rate
EPOCHS = 32  # Number of training epochs
BATCH_SIZE = 8  # Batch size for training
IMAGE_SIZE = 640  # Input image size (square)

# Image Processing Settings
# Contrast enhancement applied to the model input. Must match the setting used
# at deployment (transform_image(contrast=...) in main.py, currently "Soft").
# "Soft"/"Strong" produce a grayscale CLAHE image; None applies no CLAHE or
# median filtering and keeps the 3-channel colour image.
CONTRAST = None  # Options: "Soft" (CLAHE clip 0.1), "Strong" (CLAHE clip 0.6), None (CLAHE without median)

# Loss Function Parameters
# Skeleton Recall Loss (Kirchhoff et al. 2024, Eq. 2) 
SKELETON_WEIGHT = .5  # Weight of the skeleton recall term added to the normal loss

# Learning Rate Scheduler Parameters
WARMUP_EPOCHS = 12  # Number of warmup epochs
WARMUP_FACTOR = 0.01  # Starting learning rate multiplier for warmup

# Cross-Validation Settings
K_FOLDS = 5  # Number of folds for cross-validation
FOLD = 0  # Which fold to train on (0 to K_FOLDS-1)

# Transfer Learning Settings
RETRAIN = True  # True: warm-start the full model from RETRAIN_WEIGHTS.
                 # False: train from scratch (ImageNet-pretrained encoder only).
RETRAIN_WEIGHTS = "training/models_mosquito/mosquito_segmentation_weights_fold-1.pth"  

# Hardware Settings
DEVICE = None  # Will auto-detect if None (cuda/mps/cpu)

# Visualization Settings
SHOW_PREVIEW = True  # Set to True to display training data preview
SAVE_PREVIEW = True  # Set to True to save preview images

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
print(f"Epochs: {EPOCHS}, Batch Size: {BATCH_SIZE}")
print(f"Learning Rate: {LEARNING_RATE}")
print(f"Image Size: {int(IMAGE_SIZE*.5)}x{IMAGE_SIZE}")
print(f"Contrast: {CONTRAST}")
print(f"Fold: {FOLD} (of {K_FOLDS} folds, 0-indexed)")
print(f"Skeleton recall weight: {SKELETON_WEIGHT}")
print(f"Retrain from existing weights: {RETRAIN}")
print(f"Output Directory: {OUTPUT_DIR}")
print(f"{'='*60}\n")

# ============================================================================
# DATASET CLASS
# ============================================================================

class CustomDataset(Dataset):
    """
    Custom Dataset for segmentation training.
    
    Args:
        file_path_input: Path to .npy file containing input images
        file_path_output: Path to .npy file containing segmentation masks
        input_transforms: Transforms to apply to input images
        output_transforms: Transforms to apply to output masks
        augment_transforms: Geometric augmentation transforms
        augment_bool: Whether to apply augmentations

    Returns per item: (input image, segmentation mask, tubed skeleton of the mask).
    The tubed skeleton is derived from the ground truth AFTER augmentation, as
    prescribed by Skeleton Recall Loss (Alg. 1), and is a constant target for the
    loss - it is never computed from the prediction.
    """
    def __init__(self, file_path_input, file_path_output, input_transforms,
                 output_transforms, augment_transforms, augment_bool=False, contrast=None):
        self.input = np.load(file_path_input).astype(np.float32)
        self.output = np.load(file_path_output).astype(np.float32)
        self.input_transforms = input_transforms
        self.output_transforms = output_transforms
        self.augment_transforms = augment_transforms
        self.augment_bool = augment_bool
        self.contrast = contrast

    def __len__(self):
        return len(self.input)

    def geo_transform(self, input_img, output_img):
        """Apply geometric augmentations consistently to image and mask."""
        # Random rotation
        angle = transforms.RandomRotation.get_params((-5, 5))
        input_img = TF.rotate(input_img, angle)
        output_img = TF.rotate(output_img, angle)

        # Random horizontal flipping
        if torch.rand(1) > 0.5:
            input_img = TF.hflip(input_img)
            output_img = TF.hflip(output_img)

        # Random shear
        params = transforms.RandomAffine.get_params(
            degrees=(0, 0), translate=(0, 0),
            scale_ranges=(1, 1), shears=(-15, 15),
            img_size=(int(IMAGE_SIZE * 0.5), IMAGE_SIZE)
        )
        shear_x, shear_y = params[-1]
        input_img = TF.affine(input_img, angle=params[0], translate=params[1],
                             scale=params[2], shear=(shear_x, shear_y))
        output_img = TF.affine(output_img, angle=params[0], translate=params[1],
                              scale=params[2], shear=(shear_x, shear_y))

        return input_img, output_img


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

    @staticmethod
    def tubed_skeleton(mask, threshold=0.5):
        """
        Tubed Skeletonization of a ground truth mask (Kirchhoff et al. 2024, Alg. 1).

        1. binarize the mask
        2. skeletonize it
        3. dilate the skeleton with a diamond kernel of radius 2 to make it tubular
        4. multiply back with the mask so the tube never leaves the structure

        CPU-only and non-differentiable by design: it is applied to the label, not
        to the network output.

        Args:
            mask: (1, H, W) float tensor holding the ground truth segmentation.

        Returns:
            (1, H, W) float32 tensor with 1.0 on the tubed skeleton.
        """
        binary = mask.detach().cpu().numpy()[0] > threshold

        if not binary.any():
            return torch.zeros_like(mask, dtype=torch.float32)

        skeleton = skeletonize(binary)
        tubed = dilation(skeleton, diamond(2)) & binary

        return torch.from_numpy(tubed.astype(np.float32)).unsqueeze(0)

    def __getitem__(self, idx):
        input_img = self.input[idx]
        output_seg = self.output[idx]

        # Convert to tensors
        input_img = self.input_transforms(input_img)
        output_seg = self.output_transforms(output_seg)

        # Apply geometric augmentations if enabled
        if self.augment_bool:
            input_img, output_seg = self.geo_transform(input_img, output_seg)

        # Foreground mask from the first channel, as in the deployment pipeline
        # (taken before photometric augmentation, which can lift the background above 0)
        mask = input_img[0] != 0

        # Apply photometric augmentations if enabled
        if self.augment_bool:
            input_img = self.augment_transforms(input_img)

        # Contrast enhancement, then zero the background
        # (matches transform_image: clahe_image * mask_realigned)
        input_img = torch.clamp(input_img, 0, 1)
        input_img = self.contrast_transform(input_img, contrast=self.contrast)
        if input_img.dim() == 2:
            input_img[~mask] = 0.0
            input_img = input_img.unsqueeze(0)  # (1, H, W) grayscale
        else:
            input_img[:, ~mask] = 0.0  # (3, H, W) colour image when CONTRAST is None

        # Keep mask strictly binary after interpolation/augmentation
        output_seg = torch.clamp(output_seg, 0, 1)

        # Tubed skeleton of the ground truth, computed after augmentation so it
        # matches the geometry of this sample
        skeleton = self.tubed_skeleton(output_seg)

        return input_img, output_seg, skeleton

# ============================================================================
# LOAD DATA
# ============================================================================

print("Loading training data...")

# Construct data paths
input_path = os.path.join(DATA_PATH, f"forsegment_{EXPERIMENT}_images.npy")
output_path = os.path.join(DATA_PATH, f"forsegment_{EXPERIMENT}_segments.npy")
path_path = os.path.join(DATA_PATH, f"forsegment_{EXPERIMENT}_paths.npy")

# Check if files exist
if not os.path.exists(input_path):
    raise FileNotFoundError(f"Input data not found: {input_path}")
if not os.path.exists(output_path):
    raise FileNotFoundError(f"Output data not found: {output_path}")

# Create KFold splitter
kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)

# Load data to get length
temp_data = np.load(path_path)
n_samples = len(temp_data)
del temp_data

print(f"Total samples: {n_samples}")

# Generate all fold splits
splits = list(kf.split(np.arange(n_samples)))

# Select the specified fold
train_idx, test_idx = splits[FOLD]

print(f"Training samples: {len(train_idx)}")
print(f"Testing samples: {len(test_idx)}")

# ============================================================================
# DATA TRANSFORMATIONS AND AUGMENTATION
# ============================================================================

input_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((int(IMAGE_SIZE * 0.5), IMAGE_SIZE))
])

output_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((int(IMAGE_SIZE * 0.5), IMAGE_SIZE))
])

augment_transforms = transforms.Compose([
    v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    v2.GaussianBlur(kernel_size=5, sigma=(0.5, 1.5)),
    v2.RandomPosterize(bits=8, p=0.1),
    v2.RandomAutocontrast(p=0.1),
    v2.RandomAdjustSharpness(sharpness_factor=2.0, p=0.2),
    v2.RandomGrayscale(p=0.2),
])

# ============================================================================
# CREATE DATASETS AND DATALOADERS
# ============================================================================

print("\nCreating datasets and dataloaders...")

# Create datasets
train_dataset = CustomDataset(
    file_path_input=input_path,
    file_path_output=output_path,
    input_transforms=input_transforms,
    output_transforms=output_transforms,
    augment_transforms=augment_transforms,
    augment_bool=True,
    contrast=CONTRAST,
)

test_dataset = CustomDataset(
    file_path_input=input_path,
    file_path_output=output_path,
    input_transforms=input_transforms,
    output_transforms=output_transforms,
    augment_transforms=None,
    augment_bool=False,
    contrast=CONTRAST,
)

# Create dataloaders with subset samplers for the fold
train_sampler = SubsetRandomSampler(train_idx)
test_sampler = SubsetRandomSampler(test_idx)

train_dataloader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=train_sampler,
    num_workers=NUM_WORKERS,
)

test_dataloader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    sampler=test_sampler,
    num_workers=NUM_WORKERS,
)

print(f"Training batches: {len(train_dataloader)}")
print(f"Testing batches: {len(test_dataloader)}")

# ============================================================================
# PREVIEW DATA (Optional)
# ============================================================================

if SHOW_PREVIEW or SAVE_PREVIEW:
    print("\nGenerating data preview...")
    X_batch, y_batch, skel_batch = next(iter(train_dataloader))
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    ax = axes.flatten()
    
    for i in range(8):
        ax[i].imshow(X_batch[i][0], cmap='gray')
        ax[i].set_title(f"Input Image {i+1}")
        ax[i].axis('off')
        
        ax[i].imshow(y_batch[i][0], cmap='magma', alpha=0.5)
        ax[i].set_title(f"Segmentation Mask {i+1}")
        ax[i].axis('off')

        # Overlay the tubed skeleton used by the skeleton recall term
        skel = skel_batch[i][0].numpy()
        ax[i].imshow(np.ma.masked_where(skel == 0, skel), cmap='cool', vmin=0, vmax=1)
    
    plt.tight_layout()
    
    if SAVE_PREVIEW:
        preview_path = os.path.join(OUTPUT_DIR, f"segmentation_training_preview_fold{FOLD}.png")
        plt.savefig(preview_path, dpi=150, bbox_inches='tight')
        print(f"Preview saved to: {preview_path}")
    
    if SHOW_PREVIEW:
        plt.show()
    else:
        plt.close()

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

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


def load_warmstart_weights(model, weights_path):
    """
    Warm-start a model from a state_dict, skipping tensors whose shapes do
    not match the target model (adapted from predictor/landmark.py).

    The segmentation architecture is identical across families, so this is
    normally a full load. Only when CONTRAST differs between the source
    model and this run (grayscale vs colour input) is the first convolution
    skipped and re-initialized.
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


def get_model(retrain=RETRAIN, retrain_weights=RETRAIN_WEIGHTS):
    """
    Instantiates the CoordConv-enhanced Unet++ segmentation model.

    With retrain=False the encoder starts from ImageNet weights and the rest
    of the network from random initialization. With retrain=True the model
    is warm-started from the state_dict at retrain_weights (e.g. a model
    trained on another insect family).

    Returns:
        nn.Module: Fully constructed segmentation model.
    """
    # Create the base Unet++ model with EfficientNet-b0 encoder
    base_model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels= 1 + 2,  # image channels + 2 coord channels
        classes=1       # Binary segmentation output
    )

    # Wrap with CoordConv layer
    model = CoordConvUnet(base_model).to(DEVICE)

    if retrain:
        load_warmstart_weights(model, retrain_weights)

    return model

print("\nCreating segmentation model...")
model = get_model(retrain=RETRAIN, retrain_weights=RETRAIN_WEIGHTS)

print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

def skeleton_recall_loss(pred, skeleton, smooth=1e-6):
    """
    Skeleton Recall Loss (Kirchhoff et al. 2024, Eq. 1).

    Soft recall of the predicted probabilities on the precomputed tubed skeleton
    of the ground truth:

        L = 1 - sum(Y_skel * pred) / sum(Y_skel)

    The prediction is neither skeletonized nor thresholded. It enters as a
    continuous probability, which is what makes the term differentiable and what
    lets the network be pushed to cover the skeleton. Skeletonizing the prediction
    would reintroduce the GPU-side soft skeletonization this method exists to avoid.

    Args:
        pred: (B, 1, H, W) probabilities, sigmoid already applied, still attached
              to the autograd graph.
        skeleton: (B, 1, H, W) tubed skeleton of the ground truth, from the dataset.

    Returns:
        Scalar loss in [0, 1], pooled over the batch.
    """
    skeleton = skeleton.to(device=pred.device, dtype=pred.dtype)

    # Soft true positives on the skeleton
    soft_true_positives = torch.sum(pred * skeleton)

    # Actual positives on the skeleton
    actual_positives = torch.sum(skeleton)

    # Soft recall
    soft_recall_value = (soft_true_positives + smooth) / (actual_positives + smooth)

    return 1 - soft_recall_value


def soft_dice_loss(pred, target, smooth=1e-6):
    """Calculate Dice loss."""
    # Calculate intersection
    intersection = (pred * target).sum()

    # Calculate Dice coefficient
    dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)

    return 1 - dice


def binary_focal_loss(logits, target, alpha=0.5, gamma=3.0):
    """Calculate binary focal loss from raw logits.

    Args:
        logits: Raw model outputs, before sigmoid.
        target: Binary targets with values 0 or 1.
        alpha: Weight for positive examples.
        gamma: Focusing parameter.
    """
    target = target.float()

    # Stable binary cross-entropy from logits
    bce_loss = F.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
    )

    # Convert logits to probabilities of the true class
    probabilities = torch.sigmoid(logits)
    p_t = target * probabilities + (1 - target) * (1 - probabilities)

    # Class-balancing weight
    alpha_t = target * alpha + (1 - target) * (1 - alpha)

    focal_weight = alpha_t * (1 - p_t).pow(gamma)

    return (focal_weight * bce_loss).mean()

def combined_loss(pred, target, skeleton, weight=SKELETON_WEIGHT):
    """
    Generic loss plus Skeleton Recall Loss (Kirchhoff et al. 2024, Eq. 2).

        L = L_dice + weight * L_SkelRecall

    Args:
        pred: raw model output (logits).
        target: ground truth mask.
        skeleton: tubed skeleton of the ground truth, from the dataset.
    """

    probs = torch.sigmoid(pred)                      

    general_loss = binary_focal_loss(pred, target)   

    general_loss = general_loss + soft_dice_loss(probs, target)

    skeleton_loss = skeleton_recall_loss(probs, skeleton)

    return general_loss + weight * skeleton_loss


# ----------------------------------------------------------------------------
# Gradient sanity check
#
# The earlier implementation skeletonized the prediction, which detached it from
# the autograd graph and silently reduced the skeleton term to a constant. This
# check fails loudly if that ever happens again.
# ----------------------------------------------------------------------------

def _check_loss_is_differentiable():
    """Verify that the skeleton term contributes a non-zero gradient."""
    torch.manual_seed(0)
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    target = torch.zeros(2, 1, 16, 16)
    target[:, :, 6:10, :] = 1.0
    skeleton = torch.zeros(2, 1, 16, 16)
    skeleton[:, :, 7:9, :] = 1.0

    # Skeleton term alone, so the Dice gradient cannot mask a dead skeleton term
    loss = skeleton_recall_loss(torch.sigmoid(logits), skeleton)
    assert loss.requires_grad, "skeleton_recall_loss is detached from the graph"
    loss.backward()
    grad_on_skeleton = logits.grad[skeleton > 0].abs().sum().item()
    assert grad_on_skeleton > 0, "skeleton_recall_loss produces no gradient"
    print(f"Loss check: skeleton term is differentiable "
          f"(gradient mass on skeleton = {grad_on_skeleton:.4f})")


_check_loss_is_differentiable()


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

# Define scheduler
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_loop(dataloader, model, epoch):
    """Training loop for one epoch."""
    model.train()
    total_loss = 0
    total_IoU = 0
    total_soft_dice_loss = 0
    total_soft_recall_loss = 0
    total_batches = len(dataloader)

    for batch, (X, y, skel) in enumerate(dataloader):
        # Move to device
        X = X.to(DEVICE)
        y = y.to(DEVICE)
        skel = skel.to(DEVICE)

        # Forward pass
        pred = model(X)
        loss = combined_loss(pred, y, skel, weight=SKELETON_WEIGHT)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Calculate metrics (no_grad, so the running sums do not retain the graph)
        with torch.no_grad():
            pred = torch.sigmoid(pred)

            total_loss += loss.item()
            tp, fp, fn, tn = smp.metrics.get_stats(pred > 0.5, y > 0.5, mode='binary')
            total_IoU += smp.metrics.iou_score(tp, fp, fn, tn).mean()
            total_soft_dice_loss += soft_dice_loss(pred, y)
            total_soft_recall_loss += skeleton_recall_loss(pred, skel)

    # Average metrics
    avg_loss = total_loss / total_batches
    avg_dice = total_soft_dice_loss / total_batches
    avg_recall = total_soft_recall_loss / total_batches
    avg_iou = total_IoU / total_batches

    print(f"Epoch {epoch}: Loss: {avg_loss:.3f}, Dice: {avg_dice:.3f}, "
          f"SoftSkel-Recall: {avg_recall:.3f}, IoU: {avg_iou:.3f}")

    scheduler.step()


def test_loop(dataloader, model, epoch):
    """Validation loop for one epoch."""
    model.eval()
    total_loss = 0
    total_IoU = 0
    total_soft_dice_loss = 0
    total_soft_recall_loss = 0
    total_batches = len(dataloader)

    with torch.no_grad():
        for batch, (X, y, skel) in enumerate(dataloader):
            # Move to device
            X = X.to(DEVICE)
            y = y.to(DEVICE)
            skel = skel.to(DEVICE)

            # Forward pass
            pred = model(X)
            loss = combined_loss(pred, y, skel, weight=SKELETON_WEIGHT)

            # Calculate metrics
            pred = torch.sigmoid(pred)

            total_loss += loss.item()
            tp, fp, fn, tn = smp.metrics.get_stats(pred > 0.5, y > 0.5, mode='binary')
            total_IoU += smp.metrics.iou_score(tp, fp, fn, tn).mean()
            total_soft_dice_loss += soft_dice_loss(pred, y)
            total_soft_recall_loss += skeleton_recall_loss(pred, skel)

    # Average metrics
    avg_loss = total_loss / total_batches
    avg_dice = total_soft_dice_loss / total_batches
    avg_recall = total_soft_recall_loss / total_batches
    avg_iou = total_IoU / total_batches

    print(f"Validation: Loss: {avg_loss:.3f}, Dice: {avg_dice:.3f}, "
          f"SoftSkel-Recall: {avg_recall:.3f}, IoU: {avg_iou:.3f}")
    print("-----------------------------------------------------")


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
model_path = os.path.join(OUTPUT_DIR, f"segmentation_fold-{FOLD}.pth")
torch.save(model, model_path)
print(f"Full model saved to: {model_path}")

# Save model weights
weights_path = os.path.join(OUTPUT_DIR, f"segmentation_weights_fold-{FOLD}.pth")
torch.save(model.state_dict(), weights_path)
print(f"Model weights saved to: {weights_path}")

# ============================================================================
# EVALUATION
# ============================================================================

print(f"\n{'='*60}")
print("EVALUATING MODEL")
print(f"{'='*60}\n")


def evaluate_model(dataloader, model):
    """Evaluate model and return metrics."""
    model.eval()
    total_loss = 0
    total_IoU = 0
    total_soft_dice_loss = 0
    total_soft_recall_loss = 0
    total_batches = len(dataloader)

    with torch.no_grad():
        for batch, (X, y, skel) in enumerate(dataloader):
            X = X.to(DEVICE)
            y = y.to(DEVICE)
            skel = skel.to(DEVICE)

            pred = model(X)
            loss = combined_loss(pred, y, skel, weight=SKELETON_WEIGHT)

            pred = torch.sigmoid(pred)

            total_loss += loss.item()
            tp, fp, fn, tn = smp.metrics.get_stats(pred > 0.5, y > 0.5, mode='binary')
            total_IoU += smp.metrics.iou_score(tp, fp, fn, tn).mean()
            total_soft_dice_loss += soft_dice_loss(pred, y)
            total_soft_recall_loss += skeleton_recall_loss(pred, skel)

    avg_loss = total_loss / total_batches
    avg_dice = total_soft_dice_loss / total_batches
    avg_recall = total_soft_recall_loss / total_batches
    avg_iou = total_IoU / total_batches

    metrics = {
        "loss": avg_loss,
        "dice_loss": avg_dice.item(),
        "skeleton_recall_loss": avg_recall.item(),
        "iou": avg_iou.item()
    }

    return metrics


metrics = evaluate_model(test_dataloader, model)

# Save metrics
metrics_path = os.path.join(OUTPUT_DIR, f"evaluation_metrics_fold-{FOLD}.json")
with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent=2)

print("Evaluation Metrics:")
for key, value in metrics.items():
    print(f"  {key}: {value:.4f}")
print(f"\nMetrics saved to: {metrics_path}")

# ============================================================================
# VISUALIZATION
# ============================================================================

if SHOW_PREVIEW or SAVE_PREVIEW:
    print("\nGenerating prediction visualization...")
    
    model.eval()
    test_input, ground_truth, _ = next(iter(test_dataloader))
    test_output = model(test_input.to(DEVICE))

    fig, ax = plt.subplots(8, 4, figsize=(12, 12))
    
    for i in range(min(8, len(test_input))):
        ax[i][0].imshow(test_input[i][0], cmap='gray')
        ax[i][0].set_title("Input Image")
        ax[i][0].axis('off')

        ax[i][1].imshow(torch.sigmoid(test_output[i][0]).detach().cpu().numpy(), cmap="gist_yarg")
        ax[i][1].set_title("Predicted Mask")
        ax[i][1].axis('off')

        ax[i][2].imshow(ground_truth[i][0], cmap="gist_yarg")
        ax[i][2].set_title("Ground Truth")
        ax[i][2].axis('off')

        diff = ground_truth[i][0] - torch.sigmoid(test_output[i][0]).detach().cpu().numpy()
        ax[i][3].imshow(diff, cmap='seismic', vmin=-1, vmax=1)
        ax[i][3].set_title("Difference")
        ax[i][3].axis('off')

    plt.tight_layout()
    
    if SAVE_PREVIEW:
        viz_path = os.path.join(OUTPUT_DIR, f"predictions_fold-{FOLD}.png")
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        print(f"Predictions visualization saved to: {viz_path}")
    
    if SHOW_PREVIEW:
        plt.show()
    else:
        plt.close()

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}\n")
