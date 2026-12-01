"""
Project 2: Customer Churn Prediction — Day 50 Production Inference & Pipeline Module
Contains DomainFeatureEngineer (Scikit-learn compatible transformer) so final_model.joblib
accepts raw or cleaned subscriber records directly and applies identical cleaning,
feature engineering, imputation, scaling, one-hot encoding, and tuned scoring.
"""
import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TelecomDomainTransformer(BaseEstimator, TransformerMixin):
    """
    Deterministic, zero-leakage transformer that enforces domain cleaning rules and
    constructs the 9 engineered features inside the serialized Scikit-learn Pipeline.
    """
    def fit(self, X, y=None):
        df = X.copy()
        for col in df.select_dtypes(include='object').columns:
            mask = df[col].notnull()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

        self.online_backup_mode_ = df['OnlineBackup'].dropna().mode()[0] if 'OnlineBackup' in df.columns else 'No'
        if 'AvgMonthlyDataUsageGB' in df.columns and 'InternetService' in df.columns:
            active_net = df.loc[df['InternetService'] != 'No', 'AvgMonthlyDataUsageGB'].dropna()
            self.active_net_data_median_ = float(active_net.median()) if len(active_net) > 0 else 41.5
        else:
            self.active_net_data_median_ = 41.5
        self.sat_median_ = float(df['SatisfactionScore'].dropna().median()) if 'SatisfactionScore' in df.columns else 3.0
        self.contact_median_ = float(df['DaysSinceLastContact'].dropna().median()) if 'DaysSinceLastContact' in df.columns else 19.0
        return self

    def transform(self, X):
        df = X.copy()
        if 'CustomerID' in df.columns:
            df = df.drop(columns=['CustomerID'])
        if 'Churn' in df.columns:
            df = df.drop(columns=['Churn'])

        for col in df.select_dtypes(include='object').columns:
            mask = df[col].notnull()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

        # Domain-aware cleaning rules
        if 'OnlineBackup' in df.columns and 'InternetService' in df.columns:
            df.loc[(df['OnlineBackup'].isnull()) & (df['InternetService'] == 'No'), 'OnlineBackup'] = 'No internet service'
            df['OnlineBackup'] = df['OnlineBackup'].fillna(self.online_backup_mode_)

        if 'AvgMonthlyDataUsageGB' in df.columns and 'InternetService' in df.columns:
            df.loc[(df['AvgMonthlyDataUsageGB'].isnull()) & (df['InternetService'] == 'No'), 'AvgMonthlyDataUsageGB'] = 0.0
            df['AvgMonthlyDataUsageGB'] = df['AvgMonthlyDataUsageGB'].fillna(self.active_net_data_median_)

        if 'SatisfactionScore' in df.columns:
            df['SatisfactionScore'] = df['SatisfactionScore'].fillna(self.sat_median_).round().astype('int64')
        if 'DaysSinceLastContact' in df.columns:
            df['DaysSinceLastContact'] = df['DaysSinceLastContact'].fillna(self.contact_median_).round().astype('int64')

        # Engineered features (Day 41)
        df['Tenure_Group'] = pd.cut(
            df['TenureMonths'], bins=[-1, 12, 36, float('inf')],
            labels=['New (0-12m)', 'Medium (13-36m)', 'Long-term (37m+)']
        ).astype(str)

        df['Spending_Category'] = pd.cut(
            df['MonthlyCharges'], bins=[-0.01, 50.0, 95.0, float('inf')],
            labels=['Low Spending (<=50)', 'Medium Spending (50-95)', 'High Spending (>95)']
        ).astype(str)

        df['Avg_Historical_Monthly_Spend'] = np.where(
            df['TenureMonths'] > 0,
            (df['TotalCharges'] / df['TenureMonths']).round(2),
            df['MonthlyCharges']
        )
        df['Billing_Drift_Ratio'] = (
            df['MonthlyCharges'] / df['Avg_Historical_Monthly_Spend'].replace(0, np.nan)
        ).fillna(1.0).round(3)

        df['Data_GB_Per_Dollar'] = (df['AvgMonthlyDataUsageGB'] / df['MonthlyCharges']).round(3)

        addon_cols = [
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]
        df['Active_Addon_Count'] = sum((df[c] == 'Yes').astype(int) for c in addon_cols)

        df['Total_Service_Interactions'] = (
            df['SupportCallsLast90Days'] + (df['ComplaintRaised'] == 'Yes').astype(int)
        )

        tenure_pts = np.minimum(df['TenureMonths'] / 60.0, 1.0) * 25.0
        addon_pts = (df['Active_Addon_Count'] / 6.0) * 25.0
        sat_pts = ((df['SatisfactionScore'] - 1.0) / 4.0) * 30.0
        recency_pts = np.maximum(0.0, 1.0 - (df['DaysSinceLastContact'] / 90.0)) * 10.0
        autopay_pts = np.where(df['PaymentMethod'].str.contains('automatic', case=False, na=False), 10.0, 4.0)
        df['Engagement_Score'] = (tenure_pts + addon_pts + sat_pts + recency_pts + autopay_pts).round(2)

        df['High_Risk_Friction_Flag'] = (
            (df['ContractType'] == 'Month-to-month') &
            ((df['ComplaintRaised'] == 'Yes') | (df['SatisfactionScore'] <= 2))
        ).astype(int)

        return df


def assign_risk_tier(prob: float) -> str:
    if prob < 0.35:
        return 'Low Risk'
    elif prob < 0.65:
        return 'Medium Risk'
    return 'High Risk'


def predict_customers(input_df: pd.DataFrame, model_path: str = 'models/final_model.joblib') -> pd.DataFrame:
    """
    Loads the serialized end-to-end Pipeline and generates churn probabilities,
    binary class predictions, and calibrated risk tiers for new subscriber data.
    """
    pipeline = joblib.load(model_path)
    probs = pipeline.predict_proba(input_df)[:, 1]
    preds = pipeline.predict(input_df)

    out = pd.DataFrame({
        'CustomerID': input_df['CustomerID'].values if 'CustomerID' in input_df.columns else np.arange(len(input_df)),
        'Predicted_Churn_Probability': np.round(probs, 4),
        'Predicted_Class': preds,
        'Predicted_Label': np.where(preds == 1, 'Yes', 'No'),
        'Risk_Category': [assign_risk_tier(p) for p in probs]
    })
    return out


if __name__ == '__main__':
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base, 'data', 'processed', 'cleaned_customer_churn.csv')
    model_file = os.path.join(base, 'models', 'final_model.joblib')
    df_sample = pd.read_csv(data_file).head(10)
    results = predict_customers(df_sample, model_path=model_file)
    print(results.to_string(index=False))
