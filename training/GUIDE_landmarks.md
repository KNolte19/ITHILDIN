# Train the Landmark Model

The landmark model predicts the landmark positions from the image plus the vein segmentation. **You need a trained segmentation model first**, so do the [segmentation guide](GUIDE_segmentation.md) before this one.

All commands are run from the repository root, with the environment activated and `wandb` installed (see the segmentation guide).

## 1. Test run with the example data (about 5 minutes)

The example in `training/example/landmark/` has 6 images with 15 landmarks each. You also need `training/example/segmentation_weights_fold-0.pth` from the segmentation test run.

**a) Create the heatmaps and training arrays**

```bash
python training/generate_landmark_data.py --experiment example --n-landmarks 15
```

**b) Edit the settings** at the top of `training/train_landmark_model_local.py`:

```python
EXPERIMENT = "example"
N_LANDMARKS = 15
EPOCHS = 2
RETRAIN = False
WANDB_MODE = "disabled"
```

**c) Train**

```bash
python training/train_landmark_model_local.py
```

Output: `training/example/landmark_weights_fold-0_example.pth`

## 2. Train on your own data

Use the same dataset name as in the segmentation guide (e.g. `data_myfly`).

**a) Add your raw images and the annotation file**

```bash
mkdir -p training/example/landmark/image_raw
cp /path/to/your/images/* training/example/landmark/image_raw/
cp /path/to/landmarks.csv training/example/landmark/landmark_annotations.csv
```

The CSV is **semicolon-separated** with pixel coordinates in the *raw* images. List all X columns first, then all Y columns, counting from 0:

```csv
filename;X_0;X_1;X_2;Y_0;Y_1;Y_2
image001.jpg;537;568;492;376;445;419
image002.jpg;573;595;527;325;404;359
```

Every filename must match an image in `image_raw/` exactly, including the extension. See `training/example/landmark/landmark_annotations.csv` for a full example.

**b) Create the heatmaps and training arrays** (replace `17` with your number of landmarks)

```bash
python training/generate_landmark_data.py --experiment example --n-landmarks 17
```

Check a few images in `training/example/landmark/image_processed/` to make sure the wings were cropped correctly.

**c) Edit the settings** in `training/train_landmark_model_local.py`:

```python
EXPERIMENT = "example"
N_LANDMARKS = 17      # same as --n-landmarks
RETRAIN = True        # start from an existing model: faster, needs fewer images
RETRAIN_WEIGHTS = "./training/data_mosquito/landmark_weights_fold-0_data_mosquito.pth"
WANDB_MODE = "offline"  # or "online" after running `wandb login`
```

`SEGMENTATION_WEIGHTS` automatically points to `training/data_myfly/segmentation_weights_fold-0.pth` from the segmentation guide.

**d) Train**

```bash
python training/train_landmark_model_local.py
```

Output: `training/example/landmark_weights_fold-0_data_myfly.pth`

## Settings you may need to change

| Setting | What it does |
|---|---|
| `N_LANDMARKS` | Must match the number of landmarks in your CSV. |
| `CONTRAST` | Must be the **same** as in the segmentation script and the family's `"contrast"` entry in `config_loader.py`. |
| `RETRAIN` / `RETRAIN_WEIGHTS` | Start from an existing model. If the landmark count differs (mosquito 17, psychodidae 12, tsetse 11, drosophila 14), only the output layer is re-initialised and the script prints what was skipped. |
| `EPOCHS`, `BATCH_SIZE` | Lower `BATCH_SIZE` if you run out of GPU memory. |
| `HFLIP` | Randomly mirrors wings. Keep `True` if your data contains both left and right wings. |

## 3. Use your models in the app

Add your family to `config_loader.py`. The easiest way is to copy an existing block (e.g. `TSETSE_CONFIG`) and change:

```python
"family": "myfly",
"contrast": None,   # same as CONTRAST in both training scripts
"model_paths": {
    "segmentation": "training/example/segmentation_weights_fold-0.pth",
    "landmark": "training/example/landmark_weights_fold-0_data_myfly.pth",
    "classification": "training/example/mosquito_classifier_1_evaluation.pth",  # placeholder
},
"has_classification": False,
"N_landmarks": 17,
# plus: orientation indices, allowed_connections, semilandmarks_per_connection
```

Then add it to `AVAILABLE_FAMILIES` at the bottom of the file:

```python
"example": MYFLY_CONFIG,
```

Test it:

```bash
python analyse_folder.py training/example/landmark/image_raw --family myfly
```

## Common errors

| Error | Fix |
|---|---|
| File not found | Check the dataset name: folder, `--experiment` and `EXPERIMENT` must be identical. |
| Missing annotations / KeyError | Filenames in the CSV and `image_raw/` must match exactly. The CSV must use `;` as separator. |
| Shape mismatch on the landmark count | `N_LANDMARKS`, `--n-landmarks` and the CSV columns must agree. |
| Out of memory | Lower `BATCH_SIZE`. |

