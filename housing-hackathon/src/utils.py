import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

def load_data(file_path):
    """
    Load the dataset from CSV file.

    Args:
        file_path (str): Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataframe.
    """
    return pd.read_csv(file_path)

def save_model(model, file_path):
    """
    Save the trained model to disk.

    Args:
        model: Trained model object.
        file_path (str): Path to save the model.
    """
    joblib.dump(model, file_path)

def load_model(file_path):
    """
    Load a saved model from disk.

    Args:
        file_path (str): Path to the saved model.

    Returns:
        model: Loaded model object.
    """
    return joblib.load(file_path)

def plot_missing_values(df):
    """
    Plot heatmap of missing values.

    Args:
        df (pd.DataFrame): Input dataframe.
    """
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
    plt.title('Missing Values Heatmap')
    plt.show()

def calculate_rmsle(y_true, y_pred):
    """
    Calculate Root Mean Squared Logarithmic Error.

    Args:
        y_true (array-like): True values.
        y_pred (array-like): Predicted values.

    Returns:
        float: RMSLE score.
    """
    return np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))

def evaluate_model(y_true, y_pred):
    """
    Evaluate model performance with multiple metrics.

    Args:
        y_true (array-like): True values.
        y_pred (array-like): Predicted values.

    Returns:
        dict: Dictionary of evaluation metrics.
    """
    rmsle = calculate_rmsle(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        'RMSLE': rmsle,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }