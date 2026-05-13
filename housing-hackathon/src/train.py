import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.metrics import make_scorer
from utils import calculate_rmsle
import numpy as np

def train_models(X_train, y_train):
    """
    Train multiple regression models.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.

    Returns:
        dict: Dictionary of trained models.
    """
    models = {}

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models['Linear Regression'] = lr

    # Decision Tree
    dt = DecisionTreeRegressor(random_state=42)
    dt.fit(X_train, y_train)
    models['Decision Tree'] = dt

    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf

    # XGBoost
    xgb = XGBRegressor(random_state=42)
    xgb.fit(X_train, y_train)
    models['XGBoost'] = xgb

    return models

def hyperparameter_tuning(X_train, y_train):
    """
    Perform hyperparameter tuning for XGBoost using RMSLE.

    Args:
        X_train (pd.DataFrame): Training features.
        y_train (pd.Series): Training target.

    Returns:
        tuple: Best tuned XGBRegressor and best parameter dictionary.
    """
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'min_child_weight': [1, 3, 5],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0]
    }

    xgb = XGBRegressor(objective='reg:squarederror', random_state=42)
    rmsle_scorer = make_scorer(calculate_rmsle, greater_is_better=False)

    random_search = RandomizedSearchCV(
        xgb,
        param_grid,
        n_iter=12,
        cv=3,
        scoring=rmsle_scorer,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    random_search.fit(X_train, y_train)

    best_params = random_search.best_params_
    best_xgb = XGBRegressor(objective='reg:squarederror', random_state=42, **best_params)

    grid_search = GridSearchCV(
        best_xgb,
        {k: [v] for k, v in best_params.items()},
        cv=3,
        scoring=rmsle_scorer,
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    return grid_search.best_estimator_, grid_search.best_params_

def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split data into train and test sets.

    Args:
        X (pd.DataFrame): Features.
        y (pd.Series): Target.
        test_size (float): Test set size.
        random_state (int): Random state.

    Returns:
        tuple: X_train, X_test, y_train, y_test.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)