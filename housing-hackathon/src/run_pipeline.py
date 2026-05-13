import os
import sys
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(__file__))

from utils import load_data, save_model, calculate_rmsle
from preprocessing import preprocess_data
from feature_engineering import create_features, encode_features, prepare_for_modeling
from train import split_data, train_models, hyperparameter_tuning


def main():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'house_prices_bangalore.csv')
    df = load_data(data_path)
    print(f'Loaded dataset with shape: {df.shape}')

    df_clean = preprocess_data(df)
    df_featured = create_features(df_clean)
    df_encoded, encoders = encode_features(df_featured)
    X, y = prepare_for_modeling(df_encoded)

    # Simple outlier removal to keep model stable
    valid_idx = (X['total_sqft'] / X['bhk'] >= 300) if 'total_sqft' in X.columns else pd.Series([True] * len(X))
    X = X.loc[valid_idx]
    y = y.loc[valid_idx]

    X_train, X_test, y_train, y_test = split_data(X, y)
    print('Training dataset: ', X_train.shape, 'Validation dataset: ', X_test.shape)

    models = train_models(X_train, y_train)
    best_xgb, best_params = hyperparameter_tuning(X_train, y_train)
    print('Best XGBoost params:', best_params)

    final_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', best_xgb)
    ])
    final_pipeline.fit(X_train, y_train)

    y_pred = final_pipeline.predict(X_test)
    rmsle = calculate_rmsle(y_test, y_pred)
    print('Final pipeline RMSLE:', rmsle)

    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    save_model(final_pipeline, os.path.join(models_dir, 'final_pipeline.pkl'))
    save_model(encoders, os.path.join(models_dir, 'encoders.pkl'))
    print('Saved final_pipeline.pkl and encoders.pkl to models/')


if __name__ == '__main__':
    main()
