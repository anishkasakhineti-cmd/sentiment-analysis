# Sentiment Analysis Project

This project performs sentiment analysis on customer feedback using Logistic Regression and SVM models. It includes data preprocessing, model training, evaluation, and business insights visualizations.

## Project Structure
- `src/` — Python modules for preprocessing and modeling
- `data/` — Datasets (sample included in code)
- `notebooks/` — Jupyter notebooks (original provided)
- `outputs/` — Results and plots

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the main script:
   ```bash
   python src/main.py
   ```

## Features
- Text cleaning and TF-IDF vectorization
- Multi-class sentiment classification (Positive, Negative, Neutral)
- Model training: Logistic Regression, SVM
- Evaluation: Accuracy, classification report, confusion matrix
- Visualizations: Sentiment distribution, model comparison, review length, top keywords
- Live sentiment prediction for new reviews

## Credits
- Based on the provided Jupyter notebook
