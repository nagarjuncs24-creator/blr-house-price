import pandas as pd
import numpy as np
import re

def remove_duplicates(df):
    """
    Remove duplicate rows from dataframe.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        pd.DataFrame: Dataframe with duplicates removed.
    """
    return df.drop_duplicates()

def handle_missing_values(df):
    """
    Handle missing values for the Bengaluru house dataset.

    Args:
        df (pd.DataFrame): Input dataframe.

    Returns:
        pd.DataFrame: Dataframe with missing values handled.
    """
    if 'area' in df.columns:
        df = df.rename(columns={'area': 'total_sqft'})

    if 'price' in df.columns:
        df['price'] = pd.to_numeric(df['price'], errors='coerce') / 100000.0

    for col in ['bath', 'balcony', 'parking', 'age']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())

    for col in ['location', 'furnishing', 'property_type']:
        if col in df.columns:
            df[col] = df[col].fillna('unknown')

    if 'total_sqft' in df.columns:
        df['total_sqft'] = df['total_sqft'].apply(convert_total_sqft)

    required_fields = [col for col in ['location', 'total_sqft', 'bhk', 'price'] if col in df.columns]
    df = df.dropna(subset=required_fields)

    return df

def clean_location(location):
    """
    Clean location names: lowercase, remove special characters.

    Args:
        location (str): Location string.

    Returns:
        str: Cleaned location.
    """
    if pd.isna(location):
        return 'unknown'
    location = str(location).lower()
    location = re.sub(r'[^a-zA-Z0-9\s]', '', location)
    return location.strip()

def group_rare_locations(df, threshold=10):
    """
    Group rare locations into 'other'.

    Args:
        df (pd.DataFrame): Input dataframe.
        threshold (int): Minimum count for a location to be kept.

    Returns:
        pd.DataFrame: Dataframe with rare locations grouped.
    """
    location_counts = df['location'].value_counts()
    rare_locations = location_counts[location_counts < threshold].index
    df['location'] = df['location'].apply(lambda x: 'other' if x in rare_locations else x)
    return df

def convert_total_sqft(total_sqft):
    """
    Convert total_sqft to float, handling ranges.

    Args:
        total_sqft (str): Total sqft value.

    Returns:
        float: Converted value.
    """
    if pd.isna(total_sqft):
        return np.nan

    total_sqft = str(total_sqft).strip()

    # Handle ranges like '1000 - 1200'
    if '-' in total_sqft:
        parts = total_sqft.split('-')
        if len(parts) == 2:
            try:
                return (float(parts[0].strip()) + float(parts[1].strip())) / 2
            except ValueError:
                return np.nan

    # Handle values like '1000Sq. Yards'
    if 'sq.' in total_sqft.lower():
        parts = re.split(r'\s+', total_sqft)
        try:
            num = float(parts[0])
            if 'yard' in total_sqft.lower():
                return num * 9  # 1 sq yard = 9 sq ft
            elif 'meter' in total_sqft.lower():
                return num * 10.764  # 1 sq meter = 10.764 sq ft
            else:
                return num
        except ValueError:
            return np.nan

    # Try to convert directly
    try:
        return float(total_sqft)
    except ValueError:
        return np.nan

def preprocess_data(df):
    """
    Complete preprocessing pipeline.

    Args:
        df (pd.DataFrame): Raw dataframe.

    Returns:
        pd.DataFrame: Preprocessed dataframe.
    """
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df['location'] = df['location'].apply(clean_location)
    df = group_rare_locations(df)

    if 'total_sqft' in df.columns:
        df['total_sqft'] = df['total_sqft'].apply(convert_total_sqft)

    df = df.dropna(subset=['total_sqft', 'bhk', 'price'])
    df['bhk'] = pd.to_numeric(df['bhk'], errors='coerce')
    df = df.dropna(subset=['bhk'])
    df['bhk'] = df['bhk'].astype(int)

    return df