
<p align="left">
  <img src="./static/images/title_page.jpg" width="1200">
</p>

**Automated wing morphometric analysis and species identification for insects**

ITHILDIN turns a photo of a Diptera wing into landmark and semilandmark coordinates and predicts the species. It runs as a web app (try it at [ithildin.bnitm.de](https://ithildin.bnitm.de)) or locally on your own machine.

> The app is under active development. For the exact version described in the paper, see https://anonymous.4open.science/r/ITHILDIN-6A09/

<details>
<summary><b>Abstract</b></summary>

Diptera represent one of the most diverse insect orders, including species with essential ecological functions but also important vectors of human and animal pathogens. Their accurate species identification remains a major bottleneck in ecological and epidemiological studies. Morphological identification requires taxonomic expertise, while molecular methods are costly and not universally reliable. Wing geometric morphometrics offers an alternative, but manual landmark annotation is time-consuming and introduces observer bias. We developed ITHILDIN, a fully automated pipeline for landmark and semilandmark annotation of Diptera wings, combining UNet++ segmentation and an Hourglass landmark prediction model. Using mosquitoes as the primary model system, models were trained on 5,991 annotated images and evaluated on 12,522 images across 34 taxa. We assessed landmark annotation accuracy against human observers and ML-Morph, evaluated species identification performance using Linear Discriminant Analysis on 17 homologous landmarks and 52 semilandmarks, and tested out-of-distribution generalisation by reproducing an independent study. Transferability was demonstrated by adapting the pipeline to Drosophilidae and Glossinidae. The Hourglass model achieved a mean landmark error of 4.5 pixels (95% CI: 4.3–4.6), within human observer variability (4.7 pixels, 95% CI: 4.4–5.0) and substantially outperforming ML-Morph (12.7 pixels, 95% CI: 11.1–14.2). The semilandmark-based approach for species identification achieved 91% balanced accuracy across 34 taxa, approaching CNN performance (94%). On out-of-distribution data, the landmark pipeline generalised substantially better than the CNN and a soft-voting ensemble of the landmark and CNN classifiers achieved 88% balanced accuracy on a replicated study. Combining geometric morphometrics with deep learning provides a reproducible, interpretable, and generalisable alternative to black-box CNN classifiers for Diptera wing analysis. By acting as a consistent single observer, the system eliminates inter-observer bias, enabling large-scale and cross-study morphometric analyses of Dipteran wings. The system is publicly available at ithildin.bnitm.de and transferable to other Diptera families with moderate retraining effort.

</details>

## How it works

<p align="left">
  <img src="./static/images/workflow.jpg" width="1200">
</p>

1. **Preprocess**: remove the background, align the wing horizontally, apply contrast enhancement (CLAHE).
2. **Segment** the wing veins with a UNet++ model.
3. **Detect landmarks** with a stacked Hourglass model (image + segmentation as input).
4. **Place semilandmarks** at equal distances along the veins.
5. **Classify the species** by combining a CNN with an LDA on the (semi)landmarks.

---

## Quick start

Pick **one** of the two options below.

### Option A: Docker (easiest, just run the app)

Requires [Docker](https://docs.docker.com/get-docker/).

```bash
git clone https://github.com/KNolte19/ITHILDIN.git
cd ITHILDIN
docker compose up -d --build
```

Open http://127.0.0.1:8080. The first build takes a while (it installs R and PyTorch).

Stop it with:

```bash
docker compose down
```

NVIDIA GPU server, HTTPS key and backups: see [DOCKER.md](DOCKER.md).

### Option B: Local Python (for development and training)

Requires Python 3.10 and R 4.x ([download R](https://cran.r-project.org/)).

```bash
git clone https://github.com/KNolte19/ITHILDIN.git
cd ITHILDIN
python3.10 -m venv ithildin_env
source ithildin_env/bin/activate
pip install -r requirements.local.txt
Rscript -e "install.packages(c('geomorph','shapes','RRPP'), repos='https://cloud.r-project.org/')"
python app.py
```

Open http://localhost:5000.

- **Windows:** activate the environment with `ithildin_env\Scripts\activate`.
- **NVIDIA GPU:** use `requirements.server.txt` instead of `requirements.local.txt`.
- The device (CUDA, Apple MPS or CPU) is detected automatically.

### Analyse a whole folder without the web app

```bash
python analyse_folder.py path/to/my_images --family culicidae
```

This searches the folder and its subfolders for images and writes per-image JSON plus two CSV files (raw and Procrustes-aligned landmarks). Available families: `culicidae`, `psychodidae`, `drosophilidae`, `glossinidae`.

---

## Train your own models / add a new insect family

1. Train the segmentation model: [training/GUIDE_segmentation.md](training/GUIDE_segmentation.md)
2. Train the landmark model: [training/GUIDE_landmarks.md](training/GUIDE_landmarks.md)
3. Register the family in `config_loader.py` (see the end of the landmark guide).

Both guides start with a small example dataset in `training/example/` so you can test everything in a few minutes.

---

## Project structure

```
ITHILDIN/
├── app.py               # Flask web app
├── analyse_folder.py    # Batch analysis from the command line
├── main.py              # Pipeline: preprocess → segment → landmarks → classify
├── config_loader.py     # Settings per insect family (model paths, landmarks, ...)
├── predictor/           # Model definitions and inference
├── transform/           # Image, segmentation and landmark processing
├── analysis/            # Procrustes (R/geomorph), LDA, outlier detection, reference data
├── training/            # Training scripts, guides, example data, model weights
├── templates/, static/  # Web interface
├── scripts/             # Server helpers (backups)
└── Dockerfile, compose*.yaml
```

## Citation

If you use ITHILDIN in your research, please cite:

```
Kristopher Nolte, Jan Baumbach, Philip Kollmannsberger, Felix Gregor Sauer, Renke Lühken,
Automated landmark and semilandmark annotation for wing geometric morphometrics in Diptera using deep learning,
Ecological Informatics,
Volume 99,
2026,
104031,
ISSN 1574-9541,
https://doi.org/10.1016/j.ecoinf.2026.104031
```

## License

Copyright (C) 2026 Kristopher Nolte

This program is free software: you can redistribute it and/or modify it under the
terms of the GNU Affero General Public License as published by the Free Software
Foundation, version 3 only (AGPL-3.0-only).

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the [LICENSE](LICENSE) file for the full license text.

Because this is a network application, AGPL-3.0 section 13 applies: if you run a
modified version as a web service, you must offer its users the corresponding
source code (the web interface links to the source in its footer).

## Version

v.0.2

## Contact

Questions, bugs or ideas: please open an issue on GitHub or contact the maintainers.

## Acknowledgments

- [`rembg`](https://github.com/danielgatis/rembg) for background removal
- R's [`geomorph`](https://cran.r-project.org/package=geomorph) for morphometric analysis
