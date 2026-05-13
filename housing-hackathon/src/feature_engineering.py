import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

def create_features(df):
    """
    Create advanced features for the dataset.

    Args:
        df (pd.DataFrame): Preprocessed dataframe.

    Returns:
        pd.DataFrame: Dataframe with new features.
    """
    df = df.copy()

    # Total rooms (bhk + bath + balcony)
    df['total_rooms'] = df['bhk'] + df['bath'] + df['balcony']

    # Sqft per room
    df['sqft_per_room'] = df['total_sqft'] / df['total_rooms']

    # Area category
    df['area_category'] = pd.cut(df['total_sqft'],
                                 bins=[0, 500, 1000, 1500, 2000, np.inf],
                                 labels=['small', 'medium', 'large', 'xlarge', 'xxlarge'])

    return df

def encode_features(df, encoders=None):
    """
    Encode categorical features.

    Args:
        df (pd.DataFrame): Dataframe with features.
        encoders (dict, optional): Existing encoders for inference.

    Returns:
        pd.DataFrame: Dataframe with encoded features.
        dict: Encoders used.
    """
    df = df.copy()
    fitted = encoders is not None
    encoders = encoders or {}

    # Label encode location
    if fitted:
        le_location = encoders['location']
        df['location_encoded'] = le_location.transform(df['location'])
    else:
        le_location = LabelEncoder()
        df['location_encoded'] = le_location.fit_transform(df['location'])
        encoders['location'] = le_location

    # One-hot encode area_category
    if fitted:
        ohe_area = encoders['area_category']
        area_encoded = ohe_area.transform(df[['area_category']])
    else:
        ohe_area = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        area_encoded = ohe_area.fit_transform(df[['area_category']])
        encoders['area_category'] = ohe_area

    area_columns = [f'area_{cat}' for cat in ohe_area.categories_[0][1:]]
    if area_encoded.size > 0:
        df = pd.concat([df, pd.DataFrame(area_encoded, columns=area_columns, index=df.index)], axis=1)

    # One-hot encode furnishing
    if fitted:
        ohe_furnishing = encoders['furnishing']
        furnishing_encoded = ohe_furnishing.transform(df[['furnishing']])
    else:
        ohe_furnishing = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        furnishing_encoded = ohe_furnishing.fit_transform(df[['furnishing']])
        encoders['furnishing'] = ohe_furnishing

    furnishing_columns = [f'furnishing_{cat}' for cat in ohe_furnishing.categories_[0][1:]]
    if furnishing_encoded.size > 0:
        df = pd.concat([df, pd.DataFrame(furnishing_encoded, columns=furnishing_columns, index=df.index)], axis=1)

    # One-hot encode property_type
    if fitted:
        ohe_property = encoders['property_type']
        property_encoded = ohe_property.transform(df[['property_type']])
    else:
        ohe_property = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        property_encoded = ohe_property.fit_transform(df[['property_type']])
        encoders['property_type'] = ohe_property

    property_columns = [f'property_type_{cat}' for cat in ohe_property.categories_[0][1:]]
    if property_encoded.size > 0:
        df = pd.concat([df, pd.DataFrame(property_encoded, columns=property_columns, index=df.index)], axis=1)

    return df, encoders

def prepare_for_modeling(df):
    """
    Prepare dataframe for modeling by selecting features and target.

    Args:
        df (pd.DataFrame): Encoded dataframe.

    Returns:
        pd.DataFrame: Feature matrix.
        pd.Series or None: Target variable if present.
    """
    feature_columns = ['total_sqft', 'bath', 'balcony', 'bhk', 'parking', 'age',
                       'total_rooms', 'sqft_per_room', 'location_encoded']
    feature_columns += [col for col in df.columns if col.startswith('area_') and col != 'area_category']
    feature_columns += [col for col in df.columns if col.startswith('furnishing_')]
    feature_columns += [col for col in df.columns if col.startswith('property_type_')]

    X = df[feature_columns]
    y = df['price'] if 'price' in df.columns else None

    return X, y