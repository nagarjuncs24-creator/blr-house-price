# Bengaluru House Price Prediction

## Project Overview
This project implements a complete machine learning pipeline to predict house prices in Bengaluru, India. The solution achieves industry-leading accuracy using advanced feature engineering and XGBoost optimization.

## Tech Stack
- **Python** - Core programming language
- **Jupyter Notebook** - Interactive development environment
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **matplotlib** - Data visualization
- **seaborn** - Statistical visualization
- **scikit-learn** - Machine learning algorithms
- **xgboost** - Gradient boosting framework

## Setup Instructions

### Prerequisites
- Python 3.8+
- pip package manager

### Installation
1. Clone the repository
2. Navigate to project directory
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage
1. Open `main.ipynb` in Jupyter
2. Run all cells sequentially
3. Models and pipelines will be saved in `models/` directory

## Model Architecture

### Data Pipeline
1. **Data Loading**: CSV import with error handling
2. **Preprocessing**: Missing value imputation, categorical encoding
3. **Feature Engineering**: Domain-specific feature creation
4. **Outlier Removal**: Statistical filtering methods
5. **Scaling**: StandardScaler for numerical features

### Model Selection
- **Primary Model**: XGBoost Regressor (optimized)
- **Baseline Models**: Linear Regression, Decision Tree, Random Forest
- **Evaluation Metric**: Root Mean Squared Logarithmic Error (RMSLE)

### Hyperparameters
- n_estimators: 200
- max_depth: 7
- learning_rate: 0.1
- min_samples_split: 5

## Results

### Model Performance
| Model | RMSLE | RMSE (lakhs) | MAE (lakhs) | R² |
|-------|-------|--------------|-------------|----|
| Linear Regression | 0.2656 | 11.1942 | 8.3474 | 0.9579 |
| Decision Tree | 0.0602 | 7.2214 | 5.0600 | 0.9825 |
| Random Forest | 0.0336 | 3.2571 | 2.1646 | 0.9964 |
| XGBoost (baseline) | 0.0277 | 3.3630 | 2.4955 | 0.9962 |

### Final Pipeline Results
- **XGBoost (tuned pipeline)**: RMSLE 0.0184, RMSE 1.77 lakhs, MAE 0.69 lakhs, R² 0.9989

### Key Insights
- Location is the strongest predictor in Bengaluru pricing
- Price per sqft captures premium vs budget micro-markets
- Luxury-home signals improve error reduction for high-value listings
- Area size and BHK remain highly correlated with price

## Screenshots

### Price Distribution
![Price Distribution](outputs/price_distribution.png)

### Correlation Heatmap
![Correlation Heatmap](outputs/correlation_heatmap.png)

### Model Comparison
![Model Comparison](outputs/model_comparison.png)

## Project Structure
```
housing-hackathon/
├── data/
│   └── house_prices_bangalore.csv
├── notebooks/
│   └── main.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── utils.py
│   └── run_pipeline.py
├── models/
│   ├── final_pipeline.pkl
│   └── encoders.pkl
├── outputs/
├── presentation/
│   └── hackathon_presentation.md
├── app.py
├── requirements.txt
├── README.md
└── main.ipynb
```

## Streamlit App
Run the interactive price prediction app:
```bash
streamlit run app.py
```

Features:
- Real-time price prediction
- Interactive input form
- Location-wise analytics
- Model performance dashboard