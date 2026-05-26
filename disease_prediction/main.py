import sys
import os

# Add current directory to path so we can import src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import logging
import pandas as pd
from src.data_loader import DataLoader
from src.preprocessor import Preprocessor
from src.feature_engineering import FeatureEngineer
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator
from src.predictor import Predictor

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc="", **kwargs):
        print(desc)
        return iterable

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def print_results(dataset_name, df_shape, train_shape, test_shape, class_balance, df_results, best_model, filepath):
    print(f"\n{'━'*40}")
    print(f"{dataset_name.upper()} DATASET RESULTS")
    print(f"{'━'*40}")
    print(f"Dataset Shape: {df_shape}")
    print(f"Train/Test Split: {train_shape[0]}/{test_shape[0]}")
    print(f"Class Balance after SMOTE: {class_balance}")
    print("\nMODEL COMPARISON:")
    
    # Simple table print
    header = f"│ {'Model':<20} │ {'Accuracy':<8} │ {'Precision':<9} │ {'Recall':<6} │ {'F1-Score':<8} │ {'AUC-ROC':<7} │"
    print(f"┌{'─'*22}┬{'─'*10}┬{'─'*11}┬{'─'*8}┬{'─'*10}┬{'─'*9}┐")
    print(header)
    print(f"├{'─'*22}┼{'─'*10}┼{'─'*11}┼{'─'*8}┼{'─'*10}┼{'─'*9}┤")
    for index, row in df_results.iterrows():
        print(f"│ {index:<20} │ {row.get('Accuracy', 0)*100:>7.1f}% │ {row.get('Precision', 0)*100:>8.1f}% │ {row.get('Recall', 0)*100:>5.1f}% │ {row.get('F1-Score', 0)*100:>7.1f}% │ {row.get('AUC-ROC', 0):>7.3f} │")
    print(f"└{'─'*22}┴{'─'*10}┴{'─'*11}┴{'─'*8}┴{'─'*10}┴{'─'*9}┘")
    
    auc = df_results.loc[best_model, 'AUC-ROC'] if 'AUC-ROC' in df_results.columns else 0.0
    print(f"\nBEST MODEL: {best_model} (AUC-ROC: {auc:.3f})")
    print(f"Model saved to: {filepath}")


def main():
    print("="*60)
    print("DISEASE PREDICTION SYSTEM")
    print("="*60)
    
    loader = DataLoader()
    prep = Preprocessor()
    fe = FeatureEngineer()
    trainer = ModelTrainer()
    evaluator = Evaluator()
    predictor = Predictor()
    
    datasets = ['heart_disease', 'diabetes', 'breast_cancer']
    
    for dataset_name in tqdm(datasets, desc="Processing Datasets"):
        print(f"\nProcessing: {dataset_name.upper()}")
        
        # 1. Load data
        if dataset_name == 'heart_disease':
            df = loader.load_heart_disease()
        elif dataset_name == 'diabetes':
            df = loader.load_diabetes()
        else:
            df = loader.load_breast_cancer()
            
        # 2. Show dataset info
        loader.get_dataset_info(df, dataset_name)
        df_shape = df.shape
        
        # 3. Preprocess
        df = prep.handle_missing_values(df)
        df = prep.handle_outliers(df)
        df = prep.encode_categorical(df)
        
        # 4. Feature engineering (Create interactions & remove correlated)
        df = fe.create_interaction_features(df, dataset_name)
        df = fe.select_features_correlation(df, dataset_name=dataset_name)
        
        # Split data
        X_train_raw, X_test_raw, y_train, y_test = prep.split_data(df, target_col='target')
        
        # Scale
        X_train, X_test, scaler = prep.scale_features(X_train_raw, X_test_raw)
        
        # SMOTE
        X_train_res, y_train_res = prep.handle_imbalance(X_train, y_train)
        class_balance = y_train_res.value_counts().to_dict()
        
        # Top features using importance (for visual mostly, we will use all for training for completeness)
        top_features = fe.select_features_importance(X_train_res, y_train_res, dataset_name=dataset_name)
        
        # 5. Train all models
        models = trainer.train_all_models(X_train_res, y_train_res, X_test, y_test)
        
        # 6. Cross-validate and Evaluate
        all_results = {}
        for name, model in models.items():
            # cross_validate_results = trainer.cross_validate_model(model, X_train_res, y_train_res)
            # 8. Evaluate all models
            metrics = evaluator.evaluate_model(model, X_test, y_test, name)
            all_results[name] = metrics
            
            # 9. Plot Visualizations
            evaluator.plot_confusion_matrix(y_test, model.predict(X_test), name, dataset_name)
            evaluator.plot_learning_curves(model, X_train_res, y_train_res, name, dataset_name)
            
            # 10. SHAP analysis
            evaluator.shap_analysis(model, X_train_res, X_test, name, dataset_name)
            
        evaluator.plot_roc_curves(models, X_test, y_test, dataset_name)
        evaluator.plot_precision_recall_curve(models, X_test, y_test, dataset_name)
        
        # 12. Compare models -> save CSV report
        df_results = evaluator.compare_models(all_results, dataset_name)
        
        # Find best model
        if 'AUC-ROC' in df_results.columns and not df_results['AUC-ROC'].isna().all():
            best_model_name = df_results['AUC-ROC'].idxmax()
        else:
            best_model_name = df_results['Accuracy'].idxmax()
            
        # 7. Hyperparameter tuning for best model
        best_model_tuned, best_params = trainer.hyperparameter_tuning(best_model_name, X_train_res, y_train_res)
        
        # 11. Save best model
        feature_names = X_train_res.columns.tolist()
        filepath = predictor.save_model(best_model_tuned, scaler, feature_names, best_model_name, dataset_name)
        
        # Expected Output
        print_results(dataset_name, df_shape, X_train_raw.shape, X_test_raw.shape, class_balance, df_results, best_model_name, filepath)

    print("\nAll models trained and evaluated!")
    print("Results saved to reports/")
    print("Run: streamlit run app/app.py")

if __name__ == "__main__":
    main()
