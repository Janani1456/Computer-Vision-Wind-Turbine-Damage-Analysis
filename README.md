# Wind Turbine Blade Damage Detection

## Project Overview

This project focuses on detecting and classifying wind turbine blade damage using computer vision and deep learning. Wind turbine blades are exposed to harsh environmental conditions such as wind, rain, dust, lightning, and bird strikes, which can cause cracks, erosion, delamination, scratches, and other surface damages.

Traditional inspection methods are manual, time-consuming, costly, and sometimes unsafe. This project uses an AI-based approach to automate wind turbine blade inspection using YOLO for object detection and CLIP with cosine similarity for damage classification.

## Project Title

**Computer Vision–Driven Wind Turbine Blade Damage Analysis and Predictive Maintenance Optimization**

## Objectives

- Detect wind turbine blade defects from images.
- Classify defects as damage or dirt.
- Identify specific damage types such as crack, erosion, delamination, scratch, lightning strike, and mechanical failure.
- Use severity levels to support maintenance decision-making.
- Generate inspection results for predictive maintenance planning.

## Technologies Used

- Python
- Google Colab
- YOLOv8 / YOLOv11
- CLIP Model
- Cosine Similarity
- OpenCV
- PyTorch
- Ultralytics
- OpenCLIP
- NumPy
- Matplotlib
- PIL
- R Programming
- R Markdown

## Dataset

The dataset used for this project is a YOLO-annotated wind turbine blade dataset from Kaggle.

Dataset link:

https://www.kaggle.com/datasets/ajifoster3/yolo-annotated-wind-turbines-586x371

## Damage Classes Considered

The system considers the following wind turbine blade conditions:

- Crack
- Leading-edge erosion
- Delamination
- Lightning strike
- Bird strike
- Mechanical failure
- Discoloration
- Scratch
- Dirt

## System Architecture

The project follows a two-stage pipeline:

### Stage 1: YOLO-Based Detection

YOLO is used to detect regions of interest in wind turbine blade images. It identifies whether the detected region is:

- Damage
- Dirt

The YOLO model provides:

- Bounding box coordinates
- Confidence score
- Predicted class label

### Stage 2: CLIP-Based Damage Classification

If the detected region is classified as damage, the region is cropped and passed to the CLIP model.

CLIP compares the cropped image with predefined damage class descriptions using cosine similarity and predicts the most similar damage type.

## Severity Classification

The detected damages are mapped to severity levels:

| Severity Level | Description |
|---|---|
| Level 1 | Cosmetic or environmental issue such as dirt or light paint scuff |
| Level 2 | Minor surface erosion, monitor over time |
| Level 3 | Moderate defect, schedule maintenance |
| Level 4 | Serious structural risk, confirm with NDT and prioritize repair |
| Level 5 | Critical damage, immediate shutdown and investigation required |

## Model Performance

The YOLO-based detection model achieved the following results:

| Metric | Value |
|---|---|
| Precision | 0.723 |
| Recall | 0.673 |
| mAP@0.50 | 0.694 |
| mAP@0.50:0.95 | 0.427 |

These results show that the model provides a balanced performance for detecting turbine blade defects and supporting inspection-based maintenance decisions.

## Project Files

```text
Wind-Turbine-Blade-Damage-Detection/
│
├── Wind_Turbine_Blade_Damage_Classifier_Colab.ipynb
├── wind_turbine_colab.py
├── Wind_turbine.Rmd
├── CV_FINAL_REPORT.docx
├── wind_turbine_inspection_results.zip
└── README.md
