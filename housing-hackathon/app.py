import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing import clean_location
from feature_engineering import create_features, encode_features

# Load models and encoders
@st.cache_resource
def load_models():
    pipeline_path = os.path.join('models', 'final_pipeline.pkl')
    encoders_path = os.path.join('models', 'encoders.pkl')

    if not os.path.exists(pipeline_path) or not os.path.exists(encoders_path):
        st.error("Models not found. Please run the training pipeline first.")
        return None, None

    pipeline = joblib.load(pipeline_path)
    encoders = joblib.load(encoders_path)
    return pipeline, encoders

def main():
    st.title("🏠 Bengaluru House Price Prediction")
    st.markdown("Predict house prices in Bengaluru using advanced ML models")

    # Load models
    pipeline, encoders = load_models()
    if pipeline is None:
        return

    # Sidebar for inputs
    st.sidebar.header("Property Details")

    # Input fields
    location = st.sidebar.text_input("Location", "Whitefield")
    total_sqft = st.sidebar.number_input("Total Sqft", min_value=300, max_value=10000, value=1200)
    bhk = st.sidebar.slider("BHK", min_value=1, max_value=10, value=2)
    bath = st.sidebar.slider("Bathrooms", min_value=1, max_value=10, value=2)
    balcony = st.sidebar.slider("Balconies", min_value=0, max_value=5, value=1)
    parking = st.sidebar.slider("Parking", min_value=0, max_value=5, value=1)
    furnishing = st.sidebar.selectbox("Furnishing", ["Unfurnished", "Semi-Furnished", "Fully-Furnished"])
    property_type = st.sidebar.selectbox("Property Type", ["Apartment", "Independent House", "Villa"])
    age = st.sidebar.slider("Age (years)", min_value=0, max_value=50, value=5)
    reference_price = st.sidebar.number_input("Reference Price (lakhs, optional)", min_value=0.0, max_value=100000.0, value=0.0, step=0.1)

    # Prediction button
    if st.sidebar.button("Predict Price"):
        location_clean = clean_location(location)
        if 'location' in encoders and location_clean not in encoders['location'].classes_:
            location_clean = 'other'

        # Prepare input data for prediction only using independent features
        input_data = pd.DataFrame({
            'location': [location_clean],
            'total_sqft': [total_sqft],
            'bhk': [bhk],
            'bath': [bath],
            'balcony': [balcony],
            'parking': [parking],
            'furnishing': [furnishing],
            'property_type': [property_type],
            'age': [age]
        })

        # Create features
        input_featured = create_features(input_data)

        # Encode features using saved encoders
        input_encoded, _ = encode_features(input_featured, encoders=encoders)

        # Prepare for modeling (select features)
        from feature_engineering import prepare_for_modeling
        X, _ = prepare_for_modeling(input_encoded)

        required_cols = pipeline.feature_names_in_
        for col in required_cols:
            if col not in X.columns:
                X[col] = 0
        X = X[required_cols]

        # Make prediction
        predicted_price = pipeline.predict(X)[0]
        predicted_price_rupees = predicted_price * 100000

        # Display result
        st.success(f"🏠 Estimated Price: ₹{predicted_price_rupees:,.0f} ({predicted_price:.2f} lakhs)")

        if reference_price > 0:
            actual_price_rupees = reference_price * 100000
            price_diff_lakhs = predicted_price - reference_price
            price_diff_rupees = price_diff_lakhs * 100000
            st.info(f"Reference price: ₹{actual_price_rupees:,.0f} ({reference_price:.2f} lakhs)")
            st.metric("Difference", f"₹{price_diff_rupees:,.0f} ({price_diff_lakhs:.2f} lakhs)")

        # Additional insights
        st.subheader("Property Insights")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Price per Sqft", f"₹{(predicted_price*100000/total_sqft):,.0f}")

        with col2:
            st.metric("Sqft per BHK", f"{total_sqft/bhk:.0f}")

        with col3:
            luxury_threshold = 150  # Rough threshold
            is_luxury = "Yes" if (predicted_price*100000/total_sqft) > luxury_threshold else "No"
            st.metric("Luxury Home", is_luxury)

    # Analytics section
    st.header("📊 Location Analytics")

    # Load sample data for analytics
    try:
        data_path = os.path.join('data', 'house_prices_bangalore.csv')
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)

            # Basic analytics
            avg_price_by_location = df.groupby('location')['price'].mean().sort_values(ascending=False).head(10)

            st.subheader("Top 10 Expensive Locations")
            st.bar_chart(avg_price_by_location)

            # Price distribution
            st.subheader("Price Distribution")
            fig, ax = plt.subplots()
            ax.hist(df['price'], bins=50, alpha=0.7)
            ax.set_xlabel('Price (lakhs)')
            ax.set_ylabel('Frequency')
            st.pyplot(fig)
        else:
            st.info("Sample data not found for analytics.")
    except Exception as e:
        st.error(f"Error loading analytics: {e}")

    # Model info
    st.header("🤖 Model Information")
    st.markdown("""
    - **Algorithm**: XGBoost Regressor (optimized)
    - **RMSLE**: 0.0184
    - **R² Score**: 0.9989
    - **Features**: Location, area, BHK, bathrooms, balconies, engineered features
    """)

if __name__ == "__main__":
    main()