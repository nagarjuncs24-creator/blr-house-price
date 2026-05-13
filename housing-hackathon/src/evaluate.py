import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils import evaluate_model

def evaluate_all_models(models, X_test, y_test):
    """
    Evaluate all trained models.

    Args:
        models (dict): Dictionary of trained models.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target.

    Returns:
        pd.DataFrame: Model comparison table.
    """
    results = []

    for name, model in models.items():
        y_pred = model.predict(X_test)
        metrics = evaluate_model(y_test, y_pred)
        metrics['Model'] = name
        results.append(metrics)

    df_results = pd.DataFrame(results)
    df_results = df_results[['Model', 'RMSLE', 'RMSE', 'MAE', 'R2']]

    return df_results

def plot_model_comparison(results_df):
    """
    Plot model comparison.

    Args:
        results_df (pd.DataFrame): Model results dataframe.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    metrics = ['RMSLE', 'RMSE', 'MAE', 'R2']
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        results_df.set_index('Model')[metric].plot(kind='bar', ax=ax)
        ax.set_title(f'{metric} Comparison')
        ax.set_ylabel(metric)
        plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

def plot_predictions(y_true, y_pred, model_name):
    """
    Plot actual vs predicted values.

    Args:
        y_true (pd.Series): True values.
        y_pred (np.array): Predicted values.
        model_name (str): Name of the model.
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.title(f'Actual vs Predicted Prices - {model_name}')
    plt.show()