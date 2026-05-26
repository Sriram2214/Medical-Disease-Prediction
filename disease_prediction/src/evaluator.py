import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, matthews_corrcoef,
    roc_curve, precision_recall_curve, auc
)
from sklearn.model_selection import learning_curve
import shap

logger = logging.getLogger(__name__)

class Evaluator:
    """
    Class responsible for evaluating models and generating visualizations.
    """
    
    def __init__(self, figures_dir="reports/figures", results_dir="reports/results"):
        self.figures_dir = figures_dir
        self.results_dir = results_dir
        os.makedirs(self.figures_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

    def evaluate_model(self, model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> dict:
        """
        Calculate various evaluation metrics for a model.
        """
        logger.info(f"Evaluating model: {model_name}...")
        try:
            y_pred = model.predict(X_test)
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_prob = y_pred # Fallback
                
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            # ROC AUC only for binary/multiclass if probabilities are present
            try:
                roc = roc_auc_score(y_test, y_prob)
            except:
                roc = np.nan
                
            cm = confusion_matrix(y_test, y_pred)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            else:
                specificity = np.nan # Simplified for non-binary
                
            mcc = matthews_corrcoef(y_test, y_pred)
            
            return {
                'Accuracy': acc,
                'Precision': prec,
                'Recall': rec,
                'F1-Score': f1,
                'AUC-ROC': roc,
                'Specificity': specificity,
                'MCC': mcc
            }
        except Exception as e:
            logger.error(f"Error evaluating model {model_name}: {str(e)}")
            raise

    def plot_confusion_matrix(self, y_test, y_pred, model_name: str, dataset_name: str):
        """
        Plot and save seaborn heatmap of confusion matrix.
        """
        try:
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix - {model_name} ({dataset_name})')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_{model_name}_confusion_matrix.png"))
            plt.close()
        except Exception as e:
            logger.error(f"Error plotting CM for {model_name}: {str(e)}")

    def plot_roc_curves(self, models: dict, X_test: pd.DataFrame, y_test: pd.Series, dataset_name: str):
        """
        Plot ROC curves for all models on same graph.
        """
        try:
            plt.figure(figsize=(8, 6))
            for name, model in models.items():
                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, y_prob)
                    roc_auc = auc(fpr, tpr)
                    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curves - {dataset_name.upper()}')
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_roc_curves.png"))
            plt.close()
        except Exception as e:
            logger.error(f"Error plotting ROC curves: {str(e)}")

    def plot_precision_recall_curve(self, models: dict, X_test: pd.DataFrame, y_test: pd.Series, dataset_name: str):
        """
        Plot Precision-Recall curves for all models.
        """
        try:
            plt.figure(figsize=(8, 6))
            for name, model in models.items():
                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_test)[:, 1]
                    precision, recall, _ = precision_recall_curve(y_test, y_prob)
                    pr_auc = auc(recall, precision)
                    plt.plot(recall, precision, lw=2, label=f'{name} (AUC = {pr_auc:.3f})')
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'Precision-Recall Curves - {dataset_name.upper()}')
            plt.legend(loc="lower left")
            plt.tight_layout()
            plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_pr_curves.png"))
            plt.close()
        except Exception as e:
            logger.error(f"Error plotting PR curves: {str(e)}")

    def compare_models(self, all_results: dict, dataset_name: str) -> pd.DataFrame:
        """
        Create comparison table, plot chart, save CSV.
        Args:
            all_results: Dict of dicts -> {model_name: {metric: value}}
        """
        try:
            df_results = pd.DataFrame(all_results).T
            df_results.to_csv(os.path.join(self.results_dir, f"{dataset_name}_model_comparison.csv"))
            
            # Plot grouped bar chart for Accuracy, F1, AUC
            metrics_to_plot = ['Accuracy', 'F1-Score', 'AUC-ROC']
            available_metrics = [m for m in metrics_to_plot if m in df_results.columns]
            
            df_plot = df_results[available_metrics].reset_index().melt(id_vars='index', var_name='Metric', value_name='Score')
            plt.figure(figsize=(10, 6))
            sns.barplot(x='index', y='Score', hue='Metric', data=df_plot)
            plt.title(f'Model Comparison - {dataset_name.upper()}')
            plt.xlabel('Model')
            plt.ylabel('Score')
            plt.ylim(0, 1.1)
            plt.legend(loc='lower right')
            plt.tight_layout()
            plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_model_comparison.png"))
            plt.close()
            
            return df_results
        except Exception as e:
            logger.error(f"Error comparing models: {str(e)}")
            raise

    def plot_learning_curves(self, model, X: pd.DataFrame, y: pd.Series, model_name: str, dataset_name: str):
        """
        Plot training vs validation score vs training size.
        """
        try:
            train_sizes, train_scores, test_scores = learning_curve(
                model, X, y, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5), scoring='accuracy'
            )
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            test_mean = np.mean(test_scores, axis=1)
            test_std = np.std(test_scores, axis=1)
            
            plt.figure(figsize=(8, 6))
            plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
            plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
            plt.plot(train_sizes, test_mean, 'o-', color='green', label='Cross-validation score')
            plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='green')
            
            plt.title(f'Learning Curve - {model_name} ({dataset_name})')
            plt.xlabel('Training Set Size')
            plt.ylabel('Accuracy')
            plt.legend(loc='best')
            plt.grid()
            plt.tight_layout()
            plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_{model_name}_learning_curve.png"))
            plt.close()
        except Exception as e:
            logger.error(f"Error plotting learning curve: {str(e)}")

    def shap_analysis(self, model, X_train: pd.DataFrame, X_test: pd.DataFrame, model_name: str, dataset_name: str):
        """
        Generate SHAP summary plot and force plot.
        """
        try:
            # Random Forest or XGBoost
            if hasattr(model, 'feature_importances_'):
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test)
                
                # Some versions of SHAP TreeExplainer return list of arrays for classification
                if isinstance(shap_values, list):
                    shap_values_to_plot = shap_values[1] # for positive class
                    expected_value = explainer.expected_value[1]
                else:
                    shap_values_to_plot = shap_values
                    expected_value = explainer.expected_value
                    
                # Summary Plot
                plt.figure()
                shap.summary_plot(shap_values_to_plot, X_test, show=False)
                plt.tight_layout()
                plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_{model_name}_shap_summary.png"))
                plt.close()
                
                # Force Plot for first instance
                plt.figure()
                shap.force_plot(expected_value, shap_values_to_plot[0,:], X_test.iloc[0,:], matplotlib=True, show=False)
                plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_{model_name}_shap_force.png"), bbox_inches='tight')
                plt.close()
            else:
                logger.info(f"SHAP analysis skipped for {model_name} (not a tree-based model supported natively without background dataset).")
        except Exception as e:
            logger.error(f"Error in SHAP analysis: {str(e)}")
