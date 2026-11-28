# AI-Based Non-Invasive Anemia Detection Using Eye, Fingernail, and Palm Images with Age-Aware Classification

An AI-powered, non-invasive anemia screening system that analyzes images of the eye conjunctiva, fingernails, and palm to identify potential signs of anemia.

## Overview

Anemia is conventionally diagnosed through blood tests, which require laboratory access and an invasive sample. This project presents an accessible alternative: a deep learning system that screens for anemia from visual cues in three body regions and combines them with the patient's age for a more reliable classification.

The system uses image processing techniques with OpenCV and deep learning models, including a CNN and EfficientNetB0, to extract and analyze visual features. Information from the multiple image regions is fused with patient age to improve anemia classification. The solution is delivered as a web-based application to keep the screening process simple and user-friendly.

## Objective

To develop an accessible AI-based screening approach that supports early anemia detection without requiring invasive blood sampling.

## Key Features

- Non-invasive screening using eye, fingernail, and palm images
- Image preprocessing and enhancement using OpenCV
- Deep learning-based feature extraction with CNN and EfficientNetB0
- Multi-region image analysis
- Age-aware anemia classification
- Web-based user interface

## System Workflow

1. Eye, fingernail, and palm images are provided along with the patient's age.
2. Images are preprocessed and enhanced using OpenCV.
3. Visual features are extracted from each region using CNN and EfficientNetB0.
4. Features from all regions are combined with the patient's age.
5. The classifier outputs the anemia screening result, displayed in the web interface.

## Datasets

The system is built on publicly available datasets:

- EYES-DEFY-ANEMIA
- Palm anemia dataset
- Fingernail anemia dataset

Data quality measures include image preprocessing, dataset cleaning, duplicate removal, and patient-level data splitting to reduce data leakage.

## Technologies Used

- Python
- OpenCV
- TensorFlow / Keras
- CNN and EfficientNetB0
- Streamlit

## Project Domain

Artificial Intelligence, Deep Learning, Medical Image Processing, Healthcare Technology

## Sustainable Development Goal

SDG 3: Good Health and Well-being

## Disclaimer

This project is intended for research and educational purposes. It is a screening aid and not a substitute for clinical diagnosis. Individuals with symptoms or a positive screening result should consult a qualified healthcare professional.
