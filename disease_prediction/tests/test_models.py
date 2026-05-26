import pytest
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import DataLoader
from src.preprocessor import Preprocessor
from src.model_trainer import ModelTrainer
from src.predictor import Predictor
from sklearn.linear_model import LogisticRegression

@pytest.fixture
def dummy_data():
    return pd.DataFrame({
        'feature1': [1.0, 2.0, np.nan, 4.0, 5.0],
        'feature2': ['A', 'B', 'A', 'A', np.nan],
        'target': [0, 1, 0, 1, 0]
    })

def test_data_loading():
    loader = DataLoader()
    df_cancer = loader.load_breast_cancer()
    assert not df_cancer.empty
    assert 'target' in df_cancer.columns

def test_preprocessing(dummy_data):
    prep = Preprocessor()
    # Missing values
    df_clean = prep.handle_missing_values(dummy_data)
    assert df_clean.isnull().sum().sum() == 0
    # Encoding
    df_encoded = prep.encode_categorical(df_clean)
    assert 'feature2' not in df_encoded.select_dtypes(include=['object']).columns

def test_model_training():
    trainer = ModelTrainer()
    models = trainer.get_models()
    assert 'XGBoost' in models
    
    # Train dummy model
    X = pd.DataFrame({'f1': [1, 2, 3, 4], 'f2': [2, 3, 4, 5]})
    y = pd.Series([0, 1, 0, 1])
    
    model, t = trainer.train_model(models['Logistic Regression'], X, y)
    assert hasattr(model, 'coef_')

def test_model_saving(tmp_path):
    predictor = Predictor(models_dir=str(tmp_path))
    model = LogisticRegression()
    model.fit([[1, 2], [3, 4]], [0, 1])
    
    filepath = predictor.save_model(model, None, ['f1', 'f2'], 'Test_Model', 'test_data')
    assert os.path.exists(filepath)
    
    loaded = predictor.load_model('Test_Model', 'test_data')
    assert 'model' in loaded
    assert loaded['feature_names'] == ['f1', 'f2']

def test_prediction():
    predictor = Predictor()
    # Mocking load_model
    def mock_load(*args):
        model = LogisticRegression()
        model.fit([[1, 2], [3, 4]], [0, 1])
        return {'model': model, 'scaler': None, 'feature_names': ['f1', 'f2']}
    predictor.load_model = mock_load
    
    res = predictor.predict_single({'f1': 2, 'f2': 3}, 'Test', 'test')
    assert 'prediction' in res
    assert 'probability' in res
