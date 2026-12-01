"""
Project 2: Customer Churn Prediction — Day 42 Preprocessing Module
Reusable, leakage-free Scikit-learn preprocessing pipeline supporting both
scaled (linear/distance models) and unscaled (tree-based models) workflows.
"""
import os
from typing import Tuple, List
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = 'Churn',
    drop_cols: List[str] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Task 1: Removes non-predictive identifiers/leakage columns and encodes target y (Yes=1, No=0).
    """
    if drop_cols is None:
        drop_cols = ['CustomerID']
    cols_to_drop = [c for c in drop_cols + [target_col] if c in df.columns]
    X = df.drop(columns=cols_to_drop).copy()
    y = (df[target_col].astype(str).str.strip() == 'Yes').astype(int)
    return X, y


def get_feature_groups(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Task 2: Identifies numerical and categorical feature lists cleanly.
    """
    numeric_features = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
    scale_numeric: bool = True
) -> ColumnTransformer:
    """
    Tasks 3, 4 & 5: Constructs a leakage-free ColumnTransformer with:
      - Numeric pipeline: Median imputation + optional StandardScaler (z = (x - mu) / sigma)
      - Categorical pipeline: Most-frequent imputation + OneHotEncoder(handle_unknown='ignore')
    """
    num_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric:
        num_steps.append(('scaler', StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )
    return preprocessor


def prepare_train_test_data(
    data_path: str,
    test_size: float = 0.20,
    random_state: int = 42,
    scale_numeric: bool = True
):
    """
    Loads dataset, splits stratified 80/20 BEFORE fitting preprocessing,
    fits ColumnTransformer strictly on X_train, and transforms both X_train and X_test.
    """
    df = pd.read_csv(data_path)
    X, y = separate_features_and_target(df)
    num_cols, cat_cols = get_feature_groups(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=scale_numeric)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    return X_train_proc, X_test_proc, y_train, y_test, preprocessor, feature_names


if __name__ == '__main__':
    in_path = 'Day_41_Feature_Engineering/feature_engineered_data.csv'
    if not os.path.exists(in_path):
        in_path = 'Customer_Churn_Prediction/data/processed/feature_engineered_data.csv'
    X_tr, X_te, y_tr, y_te, prep, feat_names = prepare_train_test_data(in_path)
    print(f"Preprocessing verified! X_train: {X_tr.shape}, X_test: {X_te.shape}, Output features: {len(feat_names)}")
