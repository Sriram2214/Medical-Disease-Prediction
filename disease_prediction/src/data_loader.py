import logging
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataLoader:
    """
    Class responsible for loading and providing initial information about datasets.
    """
    
    def load_heart_disease(self) -> pd.DataFrame:
        """
        Load the Heart Disease dataset from UCI repository.
        Returns:
            pd.DataFrame: Raw heart disease data.
        """
        logger.info("Loading Heart Disease dataset...")
        try:
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
            columns = [
                'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
            ]
            df = pd.read_csv(url, names=columns, na_values='?')
            # Convert target to binary (0: no disease, 1: disease presence)
            df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
            logger.info("Heart Disease dataset loaded successfully.")
            return df
        except Exception as e:
            logger.error(f"Error loading Heart Disease dataset: {str(e)}")
            raise

    def load_diabetes(self) -> pd.DataFrame:
        """
        Load the Pima Indians Diabetes dataset.
        Returns:
            pd.DataFrame: Raw diabetes data.
        """
        logger.info("Loading Diabetes dataset...")
        try:
            # Using a reliable raw github content link for Pima Indians Diabetes dataset
            url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
            columns = [
                'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'target'
            ]
            df = pd.read_csv(url, names=columns)
            logger.info("Diabetes dataset loaded successfully.")
            return df
        except Exception as e:
            logger.error(f"Error loading Diabetes dataset: {str(e)}")
            raise

    def load_breast_cancer(self) -> pd.DataFrame:
        """
        Load the Breast Cancer dataset from sklearn.
        Returns:
            pd.DataFrame: Raw breast cancer data.
        """
        logger.info("Loading Breast Cancer dataset...")
        try:
            data = load_breast_cancer()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            logger.info("Breast Cancer dataset loaded successfully.")
            return df
        except Exception as e:
            logger.error(f"Error loading Breast Cancer dataset: {str(e)}")
            raise

    def get_dataset_info(self, df: pd.DataFrame, name: str) -> None:
        """
        Print basic information about the dataset.
        Args:
            df (pd.DataFrame): The dataset.
            name (str): Name of the dataset.
        """
        try:
            print(f"\n{'='*40}")
            print(f"DATASET INFO: {name.upper()}")
            print(f"{'='*40}")
            print(f"Shape: {df.shape}")
            print(f"\nMissing Values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
            print(f"\nClass Distribution:\n{df['target'].value_counts(normalize=True)}")
            print(f"\nData Types:\n{df.dtypes}")
            print(f"{'='*40}\n")
        except Exception as e:
            logger.error(f"Error getting dataset info: {str(e)}")
            raise
