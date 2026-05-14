

  """
  //Iterative prompt//
  
  Create a Python machine learning script for a legal aid risk-assessment problem. Use a Random Forest classifier to predict whether a case is high-risk or low-risk. Include data preprocessing, train-test split, model training, accuracy score, confusion matrix, and SHAP explanation.
  """




# Legal Aid Risk Assessment using Random Forest + SHAP
# ----------------------------------------------------
# This script:
# 1. Creates a sample legal aid dataset
# 2. Preprocesses the data
# 3. Splits into train/test sets
# 4. Trains a Random Forest classifier
# 5. Evaluates performance
# 6. Displays Confusion Matrix
# 7. Explains predictions using SHAP

# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import shap
import matplotlib.pyplot as plt

# =========================
# CREATE SAMPLE DATASET
# =========================
# Features:
# - income_level
# - prior_offenses
# - case_complexity
# - employment_status
# - age
# - legal_support_needed

data = {
    "income_level": [
        "Low", "Medium", "Low", "High", "Medium",
        "Low", "High", "Medium", "Low", "High",
        "Low", "Medium", "High", "Low", "Medium"
    ],

    "prior_offenses": [
        3, 1, 4, 0, 2,
        5, 0, 1, 4, 0,
        3, 2, 0, 5, 1
    ],

    "case_complexity": [
        "High", "Low", "High", "Low", "Medium",
        "High", "Low", "Medium", "High", "Low",
        "High", "Medium", "Low", "High", "Medium"
    ],

    "employment_status": [
        "Unemployed", "Employed", "Unemployed", "Employed", "Employed",
        "Unemployed", "Employed", "Employed", "Unemployed", "Employed",
        "Unemployed", "Employed", "Employed", "Unemployed", "Employed"
    ],

    "age": [
        22, 35, 29, 45, 40,
        24, 50, 31, 27, 48,
        23, 36, 52, 21, 38
    ],

    "legal_support_needed": [
        "Yes", "No", "Yes", "No", "No",
        "Yes", "No", "No", "Yes", "No",
        "Yes", "No", "No", "Yes", "No"
    ],

    # Target variable
    # 1 = High Risk
    # 0 = Low Risk
    "risk_label": [
        1, 0, 1, 0, 0,
        1, 0, 0, 1, 0,
        1, 0, 0, 1, 0
    ]
}

df = pd.DataFrame(data)

print("===== DATASET =====")
print(df.head())

# =========================
# DATA PREPROCESSING
# =========================

# Encode categorical columns
label_encoders = {}

categorical_columns = [
    "income_level",
    "case_complexity",
    "employment_status",
    "legal_support_needed"
]

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("\n===== PREPROCESSED DATA =====")
print(df.head())

# =========================
# FEATURE SELECTION
# =========================
X = df.drop("risk_label", axis=1)
y = df["risk_label"]

# =========================
# TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

print("\nTraining Size:", X_train.shape)
print("Testing Size:", X_test.shape)

# =========================
# MODEL TRAINING
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# MODEL EVALUATION
# =========================
accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL ACCURACY =====")
print("Accuracy:", accuracy)

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# Optional visualization
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.colorbar()

tick_marks = np.arange(2)
plt.xticks(tick_marks, ["Low Risk", "High Risk"])
plt.yticks(tick_marks, ["Low Risk", "High Risk"])

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]),
                 ha="center", va="center")

plt.show()

# =========================
# FEATURE IMPORTANCE
# =========================
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n===== FEATURE IMPORTANCE =====")
print(feature_importance)

# =========================
# SHAP EXPLANATION
# =========================
print("\n===== SHAP EXPLANATION =====")

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_test)

# Summary plot
shap.summary_plot(
    shap_values[1],
    X_test,
    feature_names=X.columns
)

# Force plot for one prediction
sample_index = 0

shap.initjs()

force_plot = shap.force_plot(
    explainer.expected_value[1],
    shap_values[1][sample_index],
    X_test.iloc[sample_index]
)

print("\nSHAP explanation generated successfully.")