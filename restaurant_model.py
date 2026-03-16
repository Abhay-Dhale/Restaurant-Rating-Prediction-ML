# ============================================
# RESTAURANT RATING PREDICTION - FULL SCRIPT
# ============================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

print("========== Loading Dataset ==========")

# Load Dataset (CHANGE FILE NAME HERE)
df = pd.read_csv("dataset.csv")

print("Dataset Loaded Successfully!\n")

# Display basic info
print("First 5 Rows:\n", df.head())
print("\nColumns:\n", df.columns)
print("\nDataset Info:\n")
print(df.info())
print("\nMissing Values:\n", df.isnull().sum())

# ============================================
# DATA PREPROCESSING
# ============================================

print("\n========== Data Preprocessing ==========")

# Drop rows where target is missing
df = df.dropna(subset=["Aggregate rating"])

# Fill numeric missing values with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# Fill categorical missing values with 'Unknown'
df.fillna("Unknown", inplace=True)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

print("Preprocessing Completed!\n")

# ============================================
# DEFINE FEATURES & TARGET
# ============================================

y = df["Aggregate rating"]
X = df.drop(["Aggregate rating"], axis=1)

# ============================================
# TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================
# FEATURE SCALING
# ============================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ============================================
# MODEL 1: LINEAR REGRESSION
# ============================================

print("========== Training Linear Regression ==========")

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print("Linear Regression MSE:", mse_lr)
print("Linear Regression R2 Score:", r2_lr)

# ============================================
# MODEL 2: DECISION TREE
# ============================================

print("\n========== Training Decision Tree ==========")

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

mse_dt = mean_squared_error(y_test, y_pred_dt)
r2_dt = r2_score(y_test, y_pred_dt)

print("Decision Tree MSE:", mse_dt)
print("Decision Tree R2 Score:", r2_dt)

# ============================================
# FEATURE IMPORTANCE (Decision Tree)
# ============================================

print("\n========== Feature Importance ==========")

importance = dt.feature_importances_
feature_importance = pd.Series(importance, index=X.columns)
top_features = feature_importance.sort_values(ascending=False).head(10)

print("\nTop 10 Important Features:\n")
print(top_features)

# Plot Feature Importance
plt.figure()
top_features.plot(kind='bar')
plt.title("Top 10 Important Features")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

# ============================================
# ACTUAL VS PREDICTED PLOT (Linear Regression)
# ============================================

plt.figure()
plt.scatter(y_test, y_pred_lr)
plt.xlabel("Actual Ratings")
plt.ylabel("Predicted Ratings")
plt.title("Actual vs Predicted Ratings (Linear Regression)")
plt.tight_layout()
plt.show()

print("\n========== Model Comparison ==========")
print("Linear Regression R2:", r2_lr)
print("Decision Tree R2:", r2_dt)

if r2_lr > r2_dt:
    print("✅ Linear Regression performs better.")
else:
    print("✅ Decision Tree performs better.")

print("\n========== TASK COMPLETED SUCCESSFULLY ==========")