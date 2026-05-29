# Disease Prediction System

An end-to-end machine learning system that predicts diseases from patient medical data using classification algorithms.

## Project Structure

```
disease_prediction/
├── data/
│   ├── raw/                  
│   └── processed/            
├── notebooks/                
├── src/
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── feature_engineering.py
│   ├── model_trainer.py
│   ├── evaluator.py
│   └── predictor.py
├── models/
│   └── saved_models/         
├── app/
│   └── app.py                
├── reports/
│   ├── figures/              
│   └── results/              
├── tests/
│   └── test_models.py
├── requirements.txt
├── config.py
└── main.py
```

## Datasets

The project uses three datasets:
1. **Heart Disease Dataset** (UCI)
2. **Diabetes Dataset** (Pima Indians)
3. **Breast Cancer Dataset** (Wisconsin)

## Setup Instructions

1. **Create and activate a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

1. **Run the Main Pipeline**:
   This will load datasets, preprocess them, train models, evaluate, and save the best models and results.
   ```bash
   cd disease_prediction
   python main.py
   ```
   *Note: Results (CSVs) and Figures (Plots, ROC, SHAP) will be saved in the `reports/` directory. Saved models will be placed in `models/saved_models/`.*

2. **Run the Streamlit Web Application**:
   Once the models have been trained and saved, launch the interactive user interface:
   ```bash
   cd disease_prediction
   streamlit run app/app.py
   ```

3. **Run Unit Tests**:
   ```bash
   cd disease_prediction
   pytest tests/test_models.py
   ```

## Features

- **Data Loading**: Automated fetching of datasets.
- **Preprocessing**: Handling missing values, outliers, encoding categorical features, scaling, and SMOTE for class imbalance.
- **Feature Engineering**: Interaction terms, correlation filtering, and feature importance selection.
- **Model Training & Tuning**: Evaluates Logistic Regression, SVM, Random Forest, and XGBoost using StratifiedKFold and GridSearchCV.
- **Evaluation & Visualizations**: Confusion matrices, ROC curves, PR curves, learning curves, SHAP explainability.
- **Streamlit App**: Interactive UI for making real-time predictions based on patient data, with beautiful metric visualizations.
