# Segmentation Training Data Preparation Checklist

Use this checklist to ensure you have everything ready before running the scripts. We have prepared a small sample dataset in `training/example/` for testing the training scripts before using your own data. The data generation scripts will create the necessary .npy files in the correct format. Make sure to run those scripts first and verify the output files are created in `training/example/` before proceeding with training. Please note that the sample dataset is very small and is only meant for testing the training pipeline, so don't expect good performance from models trained on this data. It's just to ensure that the training scripts are working correctly with the expected input format. If you want to then train on your own data use can use the same data scheme as the example dataset, but replace the images and annotations with your own.

## For Segmentation Training Data

### Before You Start

- [ ] I have raw wing images in a supported format (JPG, PNG, TIFF)
- [ ] I have chosen a name for my experiment (in this example case we use "example")
- [ ] You have installed the required Python packages and set up your environment according to the README instructions

### Folder Structure Setup

- [ ] Created folder: `training/{experiment}/segmentation/image_raw/`
- [ ] Copied all raw images to `image_raw/`

### Step 1: Process Raw Images

- [ ] Run the image processing script to align and normalize images:
    ```bash
    python training/generate_segmentation_data.py --experiment example --process-only
    ```
- [ ] Confirm that `training/{experiment}/segmentation/image_processed/` contains processed images

### Step 2: Annotate Processed Images
You can skip this process for the example dataset since we have included sample segmentation masks, but for your own data you will need to create segmentation masks for each processed image.
- [ ] Use an annotation tool (e.g., **Label Studio**, **napari-convpaint**) to create segmentation masks for each processed image in `image_processed/`
- [ ] Save the segmentation masks as PNG files with the **same filenames** as the processed images
- [ ] Place the masks in: `training/{experiment}/segmentation/segmentation_fromannotator/`
- [ ] Verify that each processed image has a corresponding mask

### Example Structure
```
training/
  └── example/
      └── segmentation/
          ├── image_raw/
          │   ├── image001.jpg
          │   ├── image002.png
          │   └── ...
          ├── image_processed/
          │   ├── image001.png
          │   ├── image002.png
          │   └── ...
          └── segmentation_fromannotator/
              ├── image001.png
              ├── image002.png
              └── ...
```

### Step 3: Create Training Arrays

- [ ] Run the script to generate the .npy arrays for training:
    ```bash
    python training/generate_segmentation_data.py --experiment example --arrays-only
    ```
- [ ] Confirm that the following files exist in `training/{experiment}/`:
  - [ ] `forsegment_{experiment}_paths.npy`
  - [ ] `forsegment_{experiment}_images.npy`
  - [ ] `forsegment_{experiment}_segments.npy`
- [ ] Loaded arrays in Python to verify shapes are correct
- [ ] Visually inspected a few samples to ensure quality

---

## Train the Segmentation Model
1. Update the script to use your experiment name if you are not using the example 
2. Run the appropriate training script or use the colab link:
    ```bash
    python training/train_segment_model_local.py
    ```

Alternatively you can also use the Colab notebook for training the segmentattion model. We provided the already generated arrays and pretrained models in the Google Drive folder, so you can directly run the training cells without having to prepare your own data first. Note that the dataset there are larger to give you a better idea of the training process and expected performance, but you can also replace those with your own data by following the same data scheme as the example dataset.

- [Train Segmentation Model](https://drive.google.com/drive/folders/1_rAI4mhnU5WG1cFDbFC4SGefEG_6-bmL?usp=share_link)

---

## Background padding

`--background-padding` defaults to **20**, matching the deployment pipeline (`main.py` calls `process_image(..., background_padding=20)`) and `generate_landmark_data.py`. This keeps the wing at the same relative size during training as at inference.

> **Important for existing datasets:** annotator masks are drawn directly on top of the images in `image_processed/`, so those images are the annotation reference frame. If your masks were annotated against images generated with a *different* padding, regenerating now shifts the images while the masks stay put and misaligns every image/mask pair. (Measured on the example data: mask overlap with the wing drops from ~99.99% to ~67% when the padding changes.)
>
> Datasets annotated under the old padding of 0 must either be re-annotated against freshly generated images, or keep using `--background-padding 0` explicitly:
> ```bash
> python training/generate_segmentation_data.py --experiment myexperiment --background-padding 0
> ```

For a new dataset, generate the processed images *before* annotating so the annotations match deployment from the start:
```bash
python training/generate_segmentation_data.py --experiment myexperiment --process-only
```

The landmark pipeline is unaffected: `generate_landmark_data.py` already uses padding 20 and transforms the landmark *coordinates* through the same pipeline, so it stays consistent automatically.

## Contrast Processing (CONTRAST)

The training scripts apply the same contrast enhancement as the deployment pipeline (`transform_image` in `transform/image_processing.py`). Set `CONTRAST` in the configuration section to one of:

- `"Soft"` (default): grayscale + CLAHE (clip_limit 0.1, 128 bins) + median filter.
- `"Strong"`: grayscale + aggressive CLAHE (clip_limit 0.6, 48 bins) + median filter.
- `None`: no CLAHE or median filtering; the model receives the 3-channel colour image. The network input layer is sized automatically (image channels + 2 CoordConv channels).

**This must match the family's `segmentation_contrast` entry in `config_loader.py`**, which is what the deployment pipeline uses for the segmentation model (default `"Soft"` for every family). If you train a segmentation model with a different contrast, update that config entry to the same value — `predictor/segmentation.py` sizes its input layer from it, so the weights will otherwise fail to load.

Only the segmentation model's contrast is configurable. The landmark model always runs on `"Soft"` and the CNN classifier always on `"Strong"`.

## Transfer Learning (RETRAIN)

Both the local script and the Colab notebook support warm-starting from an already trained segmentation model instead of training from scratch. This usually converges faster and needs less annotated data, since wing segmentation is very similar across insect families.

In the configuration section, set:

```python
RETRAIN = True
RETRAIN_WEIGHTS = "./training/models_mosquito/mosquito_segmentation_weights_fold-1.pth"
```

- `RETRAIN = False` (default): the encoder starts from ImageNet weights, the rest from random initialization.
- `RETRAIN = True`: the full model is initialized from the state_dict at `RETRAIN_WEIGHTS`. Trained weights for several families ship in `training/models_mosquito/`, `training/models_psycho/`, `training/models_tsetse/`, and `training/models_drosophila/`; you can also point at weights from a previous run of your own experiment.

The segmentation architecture is identical for all families, so any of these weight files can be loaded directly.

---
