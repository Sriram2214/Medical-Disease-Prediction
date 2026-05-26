import time
import logging
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from config import PARAM_GRIDS, RANDOM_STATE

logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Class responsible for training, cross-validating, and tuning models.
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}

    def get_models(self) -> dict:
        """
        Return dictionary of instantiated models.
        """
        logger.info("Initializing models...")
        return {
            'Logistic Regression': LogisticRegression(
                C=1.0, max_iter=1000, random_state=RANDOM_STATE
            ),
            'SVM': SVC(
                kernel='rbf', C=1.0, gamma='scale',
                probability=True, random_state=RANDOM_STATE
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100, max_depth=None,
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=100, learning_rate=0.1,
                max_depth=6, random_state=RANDOM_STATE,
                eval_metric='logloss'
            )
        }

    def train_model(self, model, X_train: pd.DataFrame, y_train: pd.Series):
        """
        Fit model and measure training time.
        Args:
            model: Unfitted estimator.
            X_train (pd.DataFrame): Training features.
            y_train (pd.Series): Training target.
        Returns:
            tuple: Trained model and time taken in seconds.
        """
        logger.info(f"Training {model.__class__.__name__}...")
        try:
            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            return model, training_time
        except Exception as e:
            logger.error(f"Error training model {model.__class__.__name__}: {str(e)}")
            raise

    def cross_validate_model(self, model, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
        """
        Perform StratifiedKFold cross validation.
        Args:
            model: Estimator to evaluate.
            X (pd.DataFrame): Features.
            y (pd.Series): Target.
            cv (int): Number of folds.
        Returns:
            dict: Mean and std of metrics.
        """
        logger.info(f"Cross-validating {model.__class__.__name__}...")
        try:
            skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
            scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
            cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring, n_jobs=-1)
            
            results = {}
            for metric in scoring:
                mean_score = np.mean(cv_results[f'test_{metric}'])
                std_score = np.std(cv_results[f'test_{metric}'])
                results[metric] = f"{mean_score:.4f} ± {std_score:.4f}"
                
            return results
        except Exception as e:
            logger.error(f"Error cross-validating {model.__class__.__name__}: {str(e)}")
            raise

    def hyperparameter_tuning(self, model_name: str, X_train: pd.DataFrame, y_train: pd.Series):
        """
        Perform GridSearchCV for a given model.
        Args:
            model_name (str): Name of the model.
            X_train (pd.DataFrame): Training features.
            y_train (pd.Series): Training target.
        Returns:
            tuple: Best estimator and best parameters.
        """
        logger.info(f"Hyperparameter tuning for {model_name}...")
        try:
            models_dict = self.get_models()
            model = models_dict[model_name]
            param_grid = PARAM_GRIDS.get(model_name, {})
            
            if not param_grid:
                logger.warning(f"No param grid found for {model_name}. Returning base model.")
                model.fit(X_train, y_train)
                return model, {}
                
            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                cv=5,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )
            grid_search.fit(X_train, y_train)
            
            logger.info(f"Best params for {model_name}: {grid_search.best_params_}")
            return grid_search.best_estimator_, grid_search.best_params_
        except Exception as e:
            logger.error(f"Error tuning {model_name}: {str(e)}")
            raise

    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Train all 4 models and return them.
        Args:
            X_train, y_train, X_test, y_test: Dataset splits.
        Returns:
            dict: Trained models.
        """
        logger.info("Training all models...")
        try:
            models_dict = self.get_models()
            trained_models = {}
            
            for name, model in models_dict.items():
                trained_model, t_time = self.train_model(model, X_train, y_train)
                trained_models[name] = trained_model
                
            return trained_models
        except Exception as e:
            logger.error(f"Error training all models: {str(e)}")
            raise
