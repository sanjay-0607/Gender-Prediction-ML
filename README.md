# Gender Prediction from Name (ML)

## Overview
Predicts gender from names using TF-IDF (character n-grams) + Naive Bayes.

## Tech Stack
Python, Pandas, Scikit-learn, Joblib

## How to Run
pip install -r requirements.txt
python main.py

## Project Structure
- main.py
- name_dataset.csv
- gender_predictor_pipeline.pkl

## Notes
- Dataset is tab/space separated (handled in code).
- Model saved using joblib (.pkl) for reuse.