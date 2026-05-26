import logging
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)

class Preprocessor:
    """
    Class responsible for data preprocessing steps.
    """
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values using median for numerical and mode for categorical features.
        Args:
            df (pd.DataFrame): Input dataframe.
        Returns:
            pd.DataFrame: Dataframe with missing values handled.
        """
        logger.info("Handling missing values...")
        try:
            df_cleaned = df.copy()
            num_cols = df_cleaned.select_dtypes(include=[np.number]).columns
            cat_cols = df_cleaned.select_dtypes(exclude=[np.number]).columns
            
            if len(num_cols) > 0:
                num_imputer = SimpleImputer(strategy='median')
                df_cleaned[num_cols] = num_imputer.fit_transform(df_cleaned[num_cols])
                
            if len(cat_cols) > 0:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                df_cleaned[cat_cols] = cat_imputer.fit_transform(df_cleaned[cat_cols])
                
            return df_cleaned
        except Exception as e:
            logger.error(f"Error handling missing values: {str(e)}")
            raise

    def handle_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> pd.DataFrame:
        """
        Cap outliers using the IQR method.
        Args:
            df (pd.DataFrame): Input dataframe.
            method (str): Method to handle outliers.
        Returns:
            pd.DataFrame: Dataframe with outliers capped.
        """
        logger.info("Handling outliers...")
        try:
            df_out = df.copy()
            # Exclude target from outlier handling
            cols = [c for c in df_out.select_dtypes(include=[np.number]).columns if c != 'target']
            
            if method == 'iqr':
                for col in cols:
                    Q1 = df_out[col].quantile(0.25)
                    Q3 = df_out[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    df_out[col] = np.where(df_out[col] < lower_bound, lower_bound, df_out[col])
                    df_out[col] = np.where(df_out[col] > upper_bound, upper_bound, df_out[col])
            return df_out
        except Exception as e:
            logger.error(f"Error handling outliers: {str(e)}")
            raise

    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features.
        Args:
            df (pd.DataFrame): Input dataframe.
        Returns:
            pd.DataFrame: Encoded dataframe.
        """
        logger.info("Encoding categorical features...")
        try:
            df_encoded = df.copy()
            cat_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
            
            for col in cat_cols:
                if df_encoded[col].nunique() <= 2:
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col])
                else:
                    df_encoded = pd.get_dummies(df_encoded, columns=[col], drop_first=True)
            return df_encoded
        except Exception as e:
            logger.error(f"Error encoding categorical features: {str(e)}")
            raise

    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame, method: str = 'standard'):
        """
        Scale features using StandardScaler or MinMaxScaler.
        Args:
            X_train (pd.DataFrame): Training features.
            X_test (pd.DataFrame): Testing features.
            method (str): Scaling method.
        Returns:
            tuple: Scaled X_train, X_test, and the scaler object.
        """
        logger.info(f"Scaling features using {method} scaler...")
        try:
            if method == 'standard':
                scaler = StandardScaler()
            else:
                scaler = MinMaxScaler()
                
            X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
            X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
            
            return X_train_scaled, X_test_scaled, scaler
        except Exception as e:
            logger.error(f"Error scaling features: {str(e)}")
            raise

    def handle_imbalance(self, X: pd.DataFrame, y: pd.Series, method: str = 'smote'):
        """
        Handle class imbalance using SMOTE.
        Args:
            X (pd.DataFrame): Features.
            y (pd.Series): Target.
            method (str): Resampling method.
        Returns:
            tuple: Resampled X and y.
        """
        logger.info("Handling class imbalance...")
        try:
            if method == 'smote':
                smote = SMOTE(random_state=42)
                X_res, y_res = smote.fit_resample(X, y)
                return X_res, y_res
            return X, y
        except Exception as e:
            logger.error(f"Error handling imbalance: {str(e)}")
            raise

    def split_data(self, df: pd.DataFrame, target_col: str, test_size: float = 0.2):
        """
        Split data into train and test sets.
        Args:
            df (pd.DataFrame): Complete dataframe.
            target_col (str): Target column name.
            test_size (float): Proportion of test set.
        Returns:
            tuple: X_train, X_test, y_train, y_test.
        """
        logger.info("Splitting data into train and test sets...")
        try:
            X = df.drop(columns=[target_col])
            y = df[target_col]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            return X_train, X_test, y_train, y_test
        except Exception as e:
            logger.error(f"Error splitting data: {str(e)}")
            raise
