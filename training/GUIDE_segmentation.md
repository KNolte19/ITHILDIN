# Train the Segmentation Model

The segmentation model finds the wing veins. Train it **before** the landmark model.

All commands are run from the repository root, with the environment from the [README](../README.MD#option-b-local-python-for-development-and-training) activated. Training also needs [Weights & Biases](https://wandb.ai) installed:

```bash
pip install wandb
```

## 1. Test run with the example data (about 5 minutes)

The example dataset in `training/example/segmentation/` already has images and masks. It is too small for a useful model. It just checks that everything works.

**a) Create the training arrays**

```bash
python training/generate_segmentation_data.py --experiment example --arrays-only
```

**b) Edit the settings** at the top of `training/train_segment_model_local.py`:

```python
EXPERIMENT = "example"
EPOCHS = 2
RETRAIN = False
WANDB_MODE = "disabled"
```

**c) Train**

```bash
python training/train_segment_model_local.py
```

Output: `training/example/segmentation_weights_fold-0.pth`. You need this file for the landmark guide.

## 2. Train on your own data

Pick a name for your dataset, e.g. `data_myfly`, and use it everywhere `data_myfly` appears below.

**a) Add your raw images** (JPG, PNG or TIFF)

```bash
mkdir -p training/example/segmentation/image_raw
cp /path/to/your/images/* training/data_myfly/segmentation/image_raw/
```

**b) Process the images** (removes the background, aligns and crops the wings)

```bash
python training/generate_segmentation_data.py --experiment example --process-only
```

**c) Draw the vein masks** on the images in `training/data_myfly/segmentation/image_processed/`, using e.g. [Label Studio](https://labelstud.io) or [napari-convpaint](https://github.com/guiwitz/napari-convpaint). Save each mask as a PNG with the **same filename** in:

```
training/example/segmentation/segmentation_fromannotator/
```

> Always annotate the *processed* images, never the raw ones. The masks have to line up with them pixel for pixel.

**d) Create the training arrays**

```bash
python training/generate_segmentation_data.py --experiment example --arrays-only
```

**e) Edit the settings** in `training/train_segment_model_local.py`:

```python
EXPERIMENT = "example"
RETRAIN = True        # start from an existing model: faster, needs fewer masks
RETRAIN_WEIGHTS = "training/data_mosquito/segmentation_weights_fold-0.pth"
WANDB_MODE = "offline"  # or "online" after running `wandb login`
```

**f) Train**

```bash
python training/train_segment_model_local.py
```

Output: `training/example/segmentation_weights_fold-0.pth`

The folder should now look like this:

```
training/example/
├── segmentation/
│   ├── image_raw/                    # your images
│   ├── image_processed/              # created in step b
│   └── segmentation_fromannotator/   # your masks
├── forsegment_data_myfly_*.npy       # created in step d
└── segmentation_weights_fold-0.pth   # trained model
```

## Settings you may need to change

| Setting | What it does |
|---|---|
| `CONTRAST` | Contrast enhancement: `"Soft"`, `"Strong"` or `None` (CLAHE without median filter). **It must be the same in this script, the landmark script and the family's `"contrast"` entry in `config_loader.py`.** |
| `RETRAIN` / `RETRAIN_WEIGHTS` | Start from an existing model instead of from scratch. Any segmentation weights from another family work, since the architecture is the same for all of them. |
| `EPOCHS`, `BATCH_SIZE` | Lower `BATCH_SIZE` if you run out of GPU memory. |
| `FOLD` | Which of the 5 cross-validation folds to train (0–4). |
| `--background-padding` | Padding around the wing (default 20, same as the app). Only change this if your masks were drawn on images made with a different padding, e.g. `--background-padding 0` for old datasets. |


**Next:** [Train the landmark model](GUIDE_landmarks.md)
