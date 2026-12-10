# Vehicle Re-Identification with CLIP-ReID

A deep-learning project for **vehicle image re-identification (Vehicle Re-ID)** using a CLIP-based vision-language representation. Given a query vehicle image, the inference service extracts its visual feature and ranks gallery images by feature distance to retrieve visually similar vehicle observations.

The repository also includes a browser-based interface and an analysis API for inspecting vehicle-description outputs and agreement statistics.

> **Research code notice:** This repository builds on the CLIP-ReID / TransReID research codebase. Dataset files and trained checkpoints are not included. You must obtain the datasets and model weights separately and configure their local paths before training or running inference.

---

## Contents

- [Overview](#overview)
- [Method](#method)
- [Features](#features)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Run the Web Application](#run-the-web-application)
- [Analysis API](#analysis-api)
- [Configuration](#configuration)
- [Results](#results)
- [Limitations and Notes](#limitations-and-notes)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Overview

Vehicle Re-ID aims to determine whether images captured by different cameras show the same vehicle. It is challenging because a vehicle may appear under different viewpoints, lighting conditions, resolutions, and camera environments.

This project uses the CLIP-ReID approach with a Vision Transformer (ViT-B/16) configuration for the VeRi dataset. The checked-in inference API is configured to load a trained checkpoint, extract features for the gallery images, and retrieve the nearest gallery matches for an uploaded query image.

## Method

The framework is based on the CLIP-ReID research approach. It uses image and text encoders initialized from CLIP and learns representations useful for image re-identification. The project configuration includes identity and triplet learning objectives, as well as image-to-text loss weighting.

The diagram below illustrates the CLIP, prompt-learning (CoOp), and CLIP-ReID stages. It is a conceptual overview of the method, not a runtime screenshot.

<!-- Architecture diagram stored in the repository at docs/clip-reid-framework.webp. -->
![CLIP-ReID framework: CLIP, CoOp and CLIP-ReID](docs/clip-reid-framework.webp)

## Features

- **Vehicle image retrieval:** upload a query image and retrieve the closest gallery images.
- **CLIP-ReID model:** inference code configured for ViT-B/16 and the VeRi dataset.
- **Ranked results:** returns the top-k gallery matches with their rank and feature distance.
- **Web interface:** Flask-backed interface served by `run_ui.py`.
- **Health endpoint:** reports model readiness, device information, and gallery size.
- **Vehicle analysis endpoints:** reads supported JSON/JSONL analysis files and CSV/Excel tables; provides per-image Llama/Qwen agreement information, including BLEU scores when both model outputs are available and Cohen's kappa values when present in the supplied tables.
- **Training and evaluation scripts:** includes stage-based CLIP-ReID training and inference/evaluation entry points.

## Repository Structure

The implementation is currently stored inside the `CLIP-ReID-master/` directory:

```text
Vehicle-re-identification/
â”œâ”€â”€ README.md
â””â”€â”€ CLIP-ReID-master/
    â”œâ”€â”€ config/                 # Configuration utilities
    â”œâ”€â”€ configs/
    â”‚   â”œâ”€â”€ veri/               # VeRi experiment configurations
    â”‚   â”œâ”€â”€ VehicleID/          # VehicleID configurations
    â”‚   â””â”€â”€ person/              # Person Re-ID configurations
    â”œâ”€â”€ datasets/               # Dataset loaders (prepare locally)
    â”œâ”€â”€ loss/                   # Re-identification loss functions
    â”œâ”€â”€ model/                  # CLIP and Re-ID model implementations
    â”œâ”€â”€ processor/              # Training and evaluation procedures
    â”œâ”€â”€ solver/                 # Optimizers and learning-rate schedules
    â”œâ”€â”€ utils/                  # Logging, metrics and utilities
    â”œâ”€â”€ Vehicle_Analysis/       # Vehicle description / analysis assets
    â”œâ”€â”€ ui/                     # HTML, CSS and JavaScript interface
    â”œâ”€â”€ outputs/                # Experiment logs and output directory
    â”œâ”€â”€ train.py
    â”œâ”€â”€ train_clipreid.py
    â”œâ”€â”€ test.py
    â”œâ”€â”€ test_clipreid.py
    â”œâ”€â”€ reid_api.py
    â”œâ”€â”€ analysis_api.py
    â””â”€â”€ run_ui.py
```

## Requirements

The original CLIP-ReID codebase documents a Python 3.8 environment and uses PyTorch, Torchvision, YACS, timm, scikit-image, tqdm, ftfy, and regex. The web/analysis components additionally use Flask, Flask-CORS, Pillow, and openpyxl for Excel analysis.

Install versions compatible with your CUDA driver, GPU, and the codebase. A starting installation (verify compatibility for your machine) is:

```bash
conda create -n clipreid python=3.8
conda activate clipreid

# Install a PyTorch/Torchvision build compatible with your CUDA setup.
# See https://pytorch.org/get-started/locally/ for the matching command.

pip install yacs timm scikit-image tqdm ftfy regex
pip install flask flask-cors pillow openpyxl
```

## Installation

Clone the repository and enter the implementation directory:

```bash
git clone https://github.com/satyabrata-sahoo228/Vehicle-re-identification.git
cd Vehicle-re-identification/CLIP-ReID-master
```

Install the dependencies listed above, then prepare the dataset and checkpoint paths described below.

## Dataset Preparation

The included VeRi experiment configuration uses the dataset name `veri`. Download VeRi-776 from its official project/source and arrange it in the directory structure expected by the dataset loader.

The repository does **not** include the original VeRi image dataset. Keep dataset images outside Git where possible, and configure the dataset root on your own machine.

Before training or starting the API, edit the relevant configuration file:

`configs/veri/vit_prom_a2000.yml`

Set `DATASETS.ROOT_DIR` to the local dataset root and set `OUTPUT_DIR` to a valid output directory. The committed configuration currently contains Windows-specific absolute paths, so these must be changed on another computer.

## Training

The main CLIP-ReID training entry point is `train_clipreid.py`. From the `CLIP-ReID-master` directory, run:

```bash
python train_clipreid.py --config_file configs/veri/vit_prom_a2000.yml
```

Training runs the configured Stage 1 and Stage 2 procedures. Check the selected YAML file for batch size, epoch count, optimizer, learning-rate schedule, input size, and output directory.

## Evaluation

Use `test_clipreid.py` with a VeRi configuration and a trained checkpoint:

```bash
python test_clipreid.py --config_file configs/veri/vit_prom_a2000.yml TEST.WEIGHT /path/to/checkpoint.pth
```

Replace the checkpoint path with the location of your trained weights. Evaluation settings such as feature normalization and re-ranking are controlled by the configuration.

## Run the Web Application

The web application uses the Flask app defined in `reid_api.py`. The launcher `run_ui.py` serves the HTML, CSS, and JavaScript files from the `ui/` directory.

### 1. Configure the model and dataset

Open `reid_api.py` and verify the paths in the project configuration section:

- `CONFIG_FILE`: the VeRi YAML configuration.
- `CHECKPOINT`: the trained CLIP-ReID checkpoint.
- `DATASETS.ROOT_DIR` in the YAML: the local dataset root.

The API checks that the configuration and checkpoint exist, loads the model, and extracts gallery features during startup. The first startup can therefore take time.

### 2. Start the server

From `CLIP-ReID-master/`:

```bash
python run_ui.py
```

Open the local address printed by the launcher (by default):

```text
http://127.0.0.1:8000
```

The launcher binds to localhost by default. This is a local development setup, not a public deployment configuration.

### API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Model readiness, device and gallery information |
| POST | `/predict` | Upload a query image and return ranked gallery matches |
| GET | `/gallery/<index>` | Serve a gallery image by index |
| GET | `/analysis?name=<filename>` | Retrieve analysis information for an image |
| GET | `/analysis/files` | List analysis files detected by the analysis module |
| GET | `/analysis/tables` | Inspect loaded CSV/Excel table information |
| GET | `/analysis/rescan` | Rescan analysis folders |

For `POST /predict`, send a multipart form request with an image field named `image`. An optional `top_k` form field controls the number of returned matches (bounded by the API to 1â€“50).

## Analysis API

The analysis module scans configured local folders for JSON/JSONL, CSV, XLSX, and XLSM files. It can associate records with an image filename. When both Llama and Qwen records are found for an image, it computes smoothed BLEU-1 through BLEU-4 agreement scores. Cohen's kappa values are read from matching rows or columns in available spreadsheet tables; they are not inferred by the API.

Ensure the analysis data folders are present and update the `ANALYSIS_DIRS` paths in `analysis_api.py` for your machine. The current source includes a machine-specific Windows path, so review it before running on another system. Do not place API keys, credentials, or private data in the repository.

## Configuration

The primary checked-in VeRi configuration is:

`configs/veri/vit_prom_a2000.yml`

Notable settings include:

- Model: `ViT-B-16`
- Input size: `256 Ã— 256`
- Dataset name: `veri`
- Training: two-stage procedure
- Loss configuration: identity, triplet, and image-to-text weights

Actual results depend on the dataset split, preprocessing, checkpoint, hardware, and training settings.

## Results

Experiment log files are stored under `outputs/veri_vit_prom_a2000/`. Add a results table here only after verifying the final evaluation log and reporting the exact dataset split, checkpoint, and metrics. No performance numbers are claimed in this README.

## Limitations and Notes

- The project is research code and may require environment-specific dependency adjustments.
- Dataset images and trained checkpoint files are not distributed in this repository.
- Update all absolute Windows paths before running on another machine.
- The web launcher binds to `127.0.0.1`; deploying publicly requires additional production configuration, security controls, and a suitable model/data host.
- The browser interface is a front end to the local Flask inference service; uploading code to GitHub does not itself deploy or run the application.
- Do not commit credentials, private analysis files, full datasets, or large model weights.

## Acknowledgements

This project builds on the CLIP-ReID research implementation and related work:

- [CLIP-ReID: Exploiting Vision-Language Model for Image Re-Identification without Concrete Text Labels](https://arxiv.org/abs/2211.13977)
- [TransReID](https://github.com/damo-cv/TransReID)
- [OpenAI CLIP](https://github.com/openai/CLIP)
- [CoOp](https://github.com/KaiyangZhou/CoOp)

Please refer to the original repositories and papers for their licenses and citation requirements.

## Citation

If you use the original CLIP-ReID method in academic work, cite the paper:

```bibtex
@article{li2022clipreid,
  title   = {CLIP-ReID: Exploiting Vision-Language Model for Image Re-Identification without Concrete Text Labels},
  author  = {Li et al.},
  journal = {arXiv preprint arXiv:2211.13977},
  year    = {2022}
}
```

---

**Maintainer:** [satyabrata-sahoo228](https://github.com/satyabrata-sahoo228)

