import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Class responsible for feature selection and engineering.
    """
    
    def __init__(self, figures_dir="reports/figures"):
        self.figures_dir = figures_dir
        os.makedirs(self.figures_dir, exist_ok=True)
        
    def select_features_rfe(self, X: pd.DataFrame, y: pd.Series, n_features: int = 10):
        """
        Select features using Recursive Feature Elimination with RandomForest.
        Args:
            X (pd.DataFrame): Features.
            y (pd.Series): Target.
            n_features (int): Number of features to select.
        Returns:
            tuple: List of selected feature names, and transformed X dataframe.
        """
        logger.info(f"Selecting top {n_features} features using RFE...")
        try:
            # Ensure n_features is not greater than the number of available features
            n_features = min(n_features, X.shape[1])
            rf = RandomForestClassifier(random_state=42)
            rfe = RFE(estimator=rf, n_features_to_select=n_features)
            rfe.fit(X, y)
            
            selected_features = X.columns[rfe.support_].tolist()
            X_transformed = X[selected_features]
            
            return selected_features, X_transformed
        except Exception as e:
            logger.error(f"Error in RFE feature selection: {str(e)}")
            raise

    def select_features_correlation(self, df: pd.DataFrame, threshold: float = 0.85, dataset_name: str = "dataset"):
        """
        Remove highly correlated features and plot correlation heatmap.
        Args:
            df (pd.DataFrame): Input dataframe.
            threshold (float): Correlation threshold for removal.
            dataset_name (str): Name of the dataset for saving plot.
        Returns:
            pd.DataFrame: Filtered dataframe.
        """
        logger.info("Removing highly correlated features...")
        try:
            corr_matrix = df.corr().abs()
            
            # Plot and save correlation heatmap
            plt.figure(figsize=(12, 10))
            sns.heatmap(df.corr(), annot=False, cmap='coolwarm', linewidths=0.5)
            plt.title(f"Correlation Heatmap - {dataset_name.upper()}")
            plt.tight_layout()
            plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_correlation_heatmap.png"))
            plt.close()
            
            # Select upper triangle of correlation matrix
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            # Find features with correlation greater than threshold
            to_drop = [column for column in upper.columns if any(upper[column] > threshold) and column != 'target']
            
            df_filtered = df.drop(columns=to_drop)
            logger.info(f"Dropped {len(to_drop)} highly correlated features.")
            return df_filtered
        except Exception as e:
            logger.error(f"Error in correlation feature selection: {str(e)}")
            raise

    def select_features_importance(self, X: pd.DataFrame, y: pd.Series, top_n: int = 10, dataset_name: str = "dataset"):
        """
        Select features using RandomForest feature importances and plot.
        Args:
            X (pd.DataFrame): Features.
            y (pd.Series): Target.
            top_n (int): Top N features to return.
            dataset_name (str): Name of the dataset for saving plot.
        Returns:
            list: Top N feature names.
        """
        logger.info(f"Selecting top {top_n} features based on importance...")
        try:
            rf = RandomForestClassifier(random_state=42)
            rf.fit(X, y)
            
            importances = rf.feature_importances_
            indices = np.argsort(importances)[::-1]
            feature_names = X.columns
            
            # Plot feature importances
            plt.figure(figsize=(10, 6))
            plt.title(f"Feature Importances - {dataset_name.upper()}")
            plt.bar(range(len(importances)), importances[indices], align="center")
            plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
            plt.xlim([-1, len(importances)])
            plt.tight_layout()
            plt.savefig(os.path.join(self.figures_dir, f"{dataset_name}_feature_importance.png"))
            plt.close()
            
            top_features = [feature_names[i] for i in indices[:top_n]]
            return top_features
        except Exception as e:
            logger.error(f"Error in feature importance selection: {str(e)}")
            raise

    def create_interaction_features(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """
        Create domain-specific interaction features.
        Args:
            df (pd.DataFrame): Input dataframe.
            dataset_name (str): Name of the dataset ('heart_disease' or 'diabetes').
        Returns:
            pd.DataFrame: Dataframe with interaction features.
        """
        logger.info(f"Creating interaction features for {dataset_name}...")
        try:
            df_engineered = df.copy()
            if dataset_name == 'heart_disease':
                if 'age' in df_engineered.columns and 'chol' in df_engineered.columns:
                    df_engineered['age_chol'] = df_engineered['age'] * df_engineered['chol']
                if 'trestbps' in df_engineered.columns and 'age' in df_engineered.columns:
                    df_engineered['trestbps_age'] = df_engineered['trestbps'] * df_engineered['age']
            elif dataset_name == 'diabetes':
                if 'BMI' in df_engineered.columns and 'Age' in df_engineered.columns:
                    df_engineered['BMI_Age'] = df_engineered['BMI'] * df_engineered['Age']
                if 'Glucose' in df_engineered.columns and 'Insulin' in df_engineered.columns:
                    df_engineered['Glucose_Insulin'] = df_engineered['Glucose'] * df_engineered['Insulin']
            return df_engineered
        except Exception as e:
            logger.error(f"Error creating interaction features: {str(e)}")
            raise
