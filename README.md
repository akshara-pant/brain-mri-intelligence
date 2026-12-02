# NeuroScan AI - Brain MRI Intelligence

An AI-powered brain MRI analysis prototype combining tumour classification, tumour-region segmentation, explainable AI, and calibrated confidence assessment in a local web application.

> **Disclaimer:** This is an academic research prototype, not a clinically validated diagnostic system. It must not be used for medical diagnosis or treatment decisions.

## Overview


NeuroScan AI provides an integrated workflow for analysing brain MRI images.

### Key Features

- **Four-class classification:** Glioma, meningioma, pituitary tumour, and no tumour.
- **Tumour segmentation:** Highlights predicted tumour regions using U-Net++.
- **Explainable AI:** Uses Grad-CAM to visualise regions influencing classification predictions.
- **Confidence calibration:** Applies temperature scaling to improve classifier confidence calibration.
- **PDF reports:** Generates structured assessment reports with predictions and visualisations.
- **Local web application:** Upload and review MRI scans through a FastAPI-powered interface.

![NeuroScan AI interface](Screenshot%202026-11-12%20141532.png)
![MRI analysis interface](Screenshot%202026-11-12%20141631.png)
![Tumour classification](Screenshot%202026-11-12%20141727.png)
![Tumour segmentation](Screenshot%202026-11-12%20141748.png)
![Grad-CAM visualisation](Screenshot%202026-11-12%20141823.png)
![PDF report](Screenshot%202026-11-12%20141903.png)

## Model Architecture

| Component | Model | Purpose |
|---|---|---|
| Classification | EfficientNet-B0 | Four-class MRI classification |
| Segmentation | U-Net++ with ResNet18 encoder | Tumour-region segmentation |
| Explainability | Grad-CAM | Classification visualisation |
| Calibration | Temperature scaling | Confidence calibration |

EfficientNet-B0 was selected after validation-based comparison with ResNet18 and MobileNetV3-Large.

## Dataset

The project uses the BRISC 2025 brain MRI dataset, containing 6,000 contrast-enhanced T1 MRI images across four categories:

- Glioma
- Meningioma
- Pituitary tumour
- No tumour

The dataset includes axial, coronal, and sagittal views with expert-provided segmentation masks.

### Dataset Split

| Split | Images |
|---|---:|
| Training | 4,806 |
| Validation | 595 |
| Testing | 599 |
| **Total** | **6,000** |

Data preparation included image integrity checks, duplicate analysis, mask validation, and dataset auditing.

The split is image-level. Patient identifiers were unavailable, so patient-level separation could not be established.

The dataset is not included in this repository.

## Evaluation Results

### Classification â€” Test Set

| Metric | Result |
|---|---:|
| Accuracy | 98.5% |
| Macro F1-score | 0.986 |
| ROC-AUC | 0.998 |
| Accuracy 95% CI | 97.5%â€“99.3% |
| Misclassified images | 9 |

### Segmentation â€” Test Evaluation

| Metric | Result |
|---|---:|
| Evaluated tumour images | 466 |
| Mean Dice score | 0.868 |
| Mean Dice 95% CI | 0.854â€“0.882 |
| Median Dice score | 0.928 |
| Glioma Dice score | 0.778 |

### Confidence Calibration

Temperature scaling was applied using validation data.

| Metric | Before calibration | After calibration |
|---|---:|---:|
| Expected Calibration Error (ECE) | 0.079 | 0.006 |

These results represent evaluation on this project's image-level test split. They do not establish clinical performance or generalisation to independent clinical populations.

## Technology Stack

- **Language:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Model Architectures:** TIMM, Segmentation Models PyTorch
- **Image Processing:** OpenCV, Pillow, Albumentations
- **Machine Learning:** Scikit-learn, SciPy
- **Explainability:** Grad-CAM
- **Backend:** FastAPI, Uvicorn
- **Visualisation:** Matplotlib, Seaborn
- **PDF Generation:** ReportLab
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```text
brain-mri-intelligence/
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ classification/
â”‚   â”‚   â””â”€â”€ efficientnet_b0/
â”‚   â”‚       â”œâ”€â”€ best.pt
â”‚   â”‚       â””â”€â”€ calibration.json
â”‚   â”œâ”€â”€ segmentation/
â”‚   â”‚   â””â”€â”€ unetpp_resnet18/
â”‚   â”‚       â””â”€â”€ best.pt
â”‚   â””â”€â”€ inference_config.json
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ app/
â”‚   â”‚   â””â”€â”€ static/
â”‚   â”œâ”€â”€ classification/
â”‚   â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ inference/
â”‚   â””â”€â”€ segmentation/
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ .gitignore
â””â”€â”€ README.md

