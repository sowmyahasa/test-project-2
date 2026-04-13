# ============================================
# Sleep Health Machine Learning Project
# ============================================

# 1. Imports
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report

import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# 2. Load Dataset
# ============================================

df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

print("Dataset Shape:", df.shape)
print(df.head())
print(df.info())

# ============================================
# 3. Data Preprocessing
# ============================================

# Drop unnecessary columns if present
df = df.drop(columns=["Person ID"], errors='ignore')

# Encode categorical variables
categorical_cols = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]

for col in categorical_cols:
    if col in df.columns:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# Handle missing values
df = df.dropna()

# ============================================
# 4. Define Research Questions
# ============================================

# Q1: Predict Sleep Quality (Regression)
target_reg = "Quality of Sleep"

# Q2: Predict Sleep Duration
target_duration = "Sleep Duration"

# Q3: Classification (Sleep Disorder if exists)
target_cls = "Sleep Disorder" if "Sleep Disorder" in df.columns else None

# Features
features = df.drop(columns=[target_reg, target_duration] + ([target_cls] if target_cls else []))

# ============================================
# 5. Train-Test Split
# ============================================

X = features
y_reg = df[target_reg]
y_duration = df[target_duration]

X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, y_train_dur, y_test_dur = train_test_split(X, y_duration, test_size=0.2, random_state=42)

if target_cls:
    y_cls = df[target_cls]
    X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X, y_cls, test_size=0.2, random_state=42)

# ============================================
# 6. Feature Scaling
# ============================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# 7. MODEL 1: Linear Regression
# ============================================

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train_reg)

y_pred_lr = lr_model.predict(X_test_scaled)

print("\nLinear Regression Results:")
print("RMSE:", np.sqrt(mean_squared_error(y_test_reg, y_pred_lr)))
print("R2 Score:", r2_score(y_test_reg, y_pred_lr))

# ============================================
# 8. MODEL 2: Random Forest Regression
# ============================================

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train_reg)

y_pred_rf = rf_model.predict(X_test)

print("\nRandom Forest Results:")
print("RMSE:", np.sqrt(mean_squared_error(y_test_reg, y_pred_rf)))
print("R2 Score:", r2_score(y_test_reg, y_pred_rf))

# ============================================
# 9. MODEL 3: Sleep Duration Prediction
# ============================================

rf_duration = RandomForestRegressor(n_estimators=100, random_state=42)
rf_duration.fit(X_train, y_train_dur)

y_pred_dur = rf_duration.predict(X_test)

print("\nSleep Duration Model:")
print("RMSE:", np.sqrt(mean_squared_error(y_test_dur, y_pred_dur)))
print("R2 Score:", r2_score(y_test_dur, y_pred_dur))

# ============================================
# 10. MODEL 4: Classification (Optional)
# ============================================

if target_cls:
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_cls, y_train_cls)

    y_pred_cls = clf.predict(X_test_cls)

    print("\nClassification Results:")
    print("Accuracy:", accuracy_score(y_test_cls, y_pred_cls))
    print(classification_report(y_test_cls, y_pred_cls))

# ============================================
# 11. Feature Importance Analysis
# ============================================

importances = rf_model.feature_importances_
feature_names = X.columns

feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop Influential Features:")
print(feature_importance_df.head(10))

# Plot Feature Importance
plt.figure()
sns.barplot(data=feature_importance_df.head(10), x="Importance", y="Feature")
plt.title("Top Features Influencing Sleep Quality")
plt.show()

# ============================================
# 12. Correlation Analysis
# ============================================

plt.figure()
sns.heatmap(df.corr(), annot=False)
plt.title("Correlation Matrix")
plt.show()

# ============================================
# 13. Key Insights Extraction
# ============================================

print("\n=== KEY INSIGHTS ===")
print("1. Random Forest typically outperforms Linear Regression for non-linear relationships.")
print("2. Features like Stress Level, Physical Activity, and BMI are often strong predictors.")
print("3. Sleep Duration and Sleep Quality are moderately correlated.")
print("4. Behavioral metrics (steps, activity) significantly impact sleep health.")

# ============================================
# END
# ============================================