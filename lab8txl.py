import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate

# =================================================================
# BÀI 1: XÂY DỰNG PIPELINE TỔNG QUÁT (ITA105 - LAB 8)
# =================================================================

class TimeFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X_copy = pd.to_datetime(X.iloc[:, 0])
        return np.c_[X_copy.dt.month, X_copy.dt.quarter]

num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

text_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=50))
])

time_pipeline = Pipeline([
    ('extractor', TimeFeatureExtractor()),
    ('imputer', SimpleImputer(strategy='mean'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, ['age', 'price_history']),
        ('cat', cat_pipeline, ['city', 'type']),
        ('text', text_pipeline, 'description'),
        ('time', time_pipeline, ['timestamp'])
    ]
)

# =================================================================
# BÀI 2 & 3: KIỂM THỬ VÀ TÍCH HỢP MÔ HÌNH
# =================================================================

full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

data_demo = pd.DataFrame({
    'age': [25, 30, np.nan, 45, 22, 35, 40, 28, 33, 38],
    'price_history': [100, 200, 150, np.nan, 120, 300, 250, 180, 210, 220],
    'city': ['Hanoi', 'Vinh', 'Hanoi', 'HCM', 'Vinh', 'HCM', 'Hanoi', 'Vinh', 'Danang', 'Hanoi'],
    'type': ['A', 'B', 'A', 'C', 'B', 'A', 'B', 'C', 'A', 'B'],
    'description': ['good product', 'bad quality', 'excellent', 'normal', 'good', 'bad', 'great', 'okay', 'nice', 'bad'],
    'timestamp': pd.date_range('2026-01-01', periods=10),
    'target_price': [110, 210, 155, 400, 130, 310, 260, 190, 220, 230]
})

cv_results = cross_validate(full_pipeline, data_demo, data_demo['target_price'], 
                            cv=3, scoring=['neg_mean_squared_error', 'r2'])

print("--- KẾT QUẢ KIỂM THỬ PIPELINE ---")
# Đã xóa [cite: 43] ở dòng này
print(f"R2 Score trung bình: {cv_results['test_r2'].mean():.4f}")

# =================================================================
# BÀI 4: TRIỂN KHAI SẢN PHẨM (INFERENCE)
# =================================================================

full_pipeline.fit(data_demo, data_demo['target_price'])
joblib.dump(full_pipeline, 'model_pipeline_ita105.pkl')

def predict_price(new_data_df):
    model = joblib.load('model_pipeline_ita105.pkl')
    preds = model.predict(new_data_df)
    return preds

new_house = pd.DataFrame({
    'age': [27],
    'price_history': [160],
    'city': ['Vinh'], 
    'type': ['B'],
    'description': ['brand new house in center'],
    'timestamp': [pd.Timestamp('2026-05-01')]
})

prediction = predict_price(new_house)
# Đã xóa [cite: 52] ở dòng này
print(f"\nDự đoán giá nhà cho dữ liệu mới: {prediction[0]:.2f}")