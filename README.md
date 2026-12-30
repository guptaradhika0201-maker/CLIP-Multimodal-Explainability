# Multimodal Explainability of CLIP Using LIME

## Project Overview

This project explores the interpretability of CLIP (Contrastive Language–Image Pre-training), a vision-language model, using a LIME-inspired multimodal explainability approach.

The objective is to identify which image regions and textual features contribute to image-text similarity predictions.

## Objectives

- Interpret the predictions of a pretrained CLIP model.
- Identify influential image regions and textual features.
- Visualize feature contributions across both modalities.
- Evaluate explanation faithfulness through region masking.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- NumPy
- Scikit-learn
- Scikit-image
- Matplotlib

## Model and Dataset

| Component | Details |
|-----------|---------|
| Model | CLIP ViT-B/32 |
| Dataset | Flickr8k |
| Explainability Method | LIME-inspired approach |
| Image Segmentation | SLIC |
| Surrogate Model | Linear Regression |
| Perturbations | 250 |

## Methodology

1. Load the pretrained CLIP model.
2. Extract an image-caption pair from Flickr8k.
3. Segment the image into superpixels using SLIC.
4. Generate 250 image-text perturbations.
5. Compute similarity scores using CLIP.
6. Train a linear regression surrogate model.
7. Estimate image and word feature importance.
8. Visualize feature contributions.
9. Evaluate explanation faithfulness by masking influential regions.

## Project Structure

```text
CLIP-Multimodal-Explainability/
├── CLIP_Multimodal_Explainability.ipynb
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Installation

Clone the repository.

```bash
git clone https://github.com/guptaradhika0201-maker/CLIP-Multimodal-Explainability.git
```

Navigate to the project directory.

```bash
cd CLIP-Multimodal-Explainability
```

Install the required dependencies.

```bash
pip install -r requirements.txt
```

## Expected Outputs

- Image feature importance heatmap.
- Word-level importance visualization.
- Original and masked image comparison.
- Image-text similarity scores before and after masking.

## Future Improvements

- Evaluate explanation faithfulness across multiple image-caption pairs.
- Compare LIME with other explainability techniques such as SHAP.
- Explore additional vision-language models.

## Author

**Radhika Gupta**  
M.Tech – Information Technology  
ABV-IIITM Gwalior
