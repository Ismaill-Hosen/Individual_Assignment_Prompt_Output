

  """
  //Master prompt//
  
Act as a Machine Learning Engineer. Generate a complete and well-commented Python script for a legal aid risk-assessment classification task.
The goal is to build a model that predicts whether a legal aid case is low-risk or high-risk, while also explaining the model’s decision to reduce the black-box problem.
Use a synthetic dataset instead of real legal records because legal data may contain private and sensitive information. The dataset should contain at least 500 samples and the following features: case_urgency, financial_hardship, case_complexity, prior_legal_issues, evidence_strength, and vulnerability_score.
The target variable should be risk_level, where 0 = low-risk case and 1 = high-risk case.
The script must import the required libraries, create the synthetic dataset with a fixed random seed, split the data into training and testing sets using an 80:20 ratio, train a Random Forest classifier, evaluate the model using accuracy, precision, recall, F1-score, classification report, and confusion matrix, and apply SHAP to explain the model.
Generate a SHAP summary plot for global explanation and a SHAP waterfall or force plot for one individual prediction. Save the confusion matrix and SHAP summary plot as image files. The final script should be clean, readable, and suitable for an Artificial Intelligence assignment.
"""
 
# ============================================================
# Legal Aid Risk Assessment using Machine Learning
# ------------------------------------------------------------
# Author : Machine Learning Engineer
# Task   : Predict whether a legal aid case is
#          Low-Risk (0) or High-Risk (1)
#
# Model  : Random Forest Classifier
# Explainability : SHAP (SHapley Additive exPlanations)
#
# This project uses SYNTHETIC DATA to avoid privacy issues
# related to real legal records.
# ============================================================

# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import shap

# Set style for plots
sns.set(style="whitegrid")

# =========================
# 2. CREATE SYNTHETIC DATASET
# =========================

# Fixed random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 500

# Generate synthetic features
case_urgency = np.random.randint(1, 11, n_samples)
financial_hardship = np.random.randint(1, 11, n_samples)
case_complexity = np.random.randint(1, 11, n_samples)
prior_legal_issues = np.random.randint(0, 6, n_samples)
evidence_strength = np.random.randint(1, 11, n_samples)
vulnerability_score = np.random.randint(1, 11, n_samples)

# ------------------------------------------------------------
# Create target variable (risk_level)
#
# Logic:
# Higher urgency, hardship, complexity, prior issues,
# and vulnerability increase risk.
#
# Strong evidence reduces risk.
# ------------------------------------------------------------

risk_score = (
    0.25 * case_urgency +
    0.20 * financial_hardship +
    0.25 * case_complexity +
    0.15 * prior_legal_issues -
    0.20 * evidence_strength +
    0.25 * vulnerability_score
)

# Convert to binary target
# If risk_score > threshold => High Risk (1)
# Else => Low Risk (0)

threshold = np.median(risk_score)

risk_level = (risk_score > threshold).astype(int)

# Create DataFrame
df = pd.DataFrame({
    "case_urgency": case_urgency,
    "financial_hardship": financial_hardship,
    "case_complexity": case_complexity,
    "prior_legal_issues": prior_legal_issues,
    "evidence_strength": evidence_strength,
    "vulnerability_score": vulnerability_score,
    "risk_level": risk_level
})

# Display first 5 rows
print("\n===== SAMPLE DATA =====")
print(df.head())

# =========================
# 3. SPLIT FEATURES & TARGET
# =========================

X = df.drop("risk_level", axis=1)
y = df["risk_level"]

# Train-Test Split (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# =========================
# 4. TRAIN RANDOM FOREST MODEL
# =========================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# =========================
# 5. MAKE PREDICTIONS
# =========================

y_pred = rf_model.predict(X_test)

# =========================
# 6. EVALUATE MODEL
# =========================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# =========================
# 7. CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=["Low Risk", "High Risk"],
    yticklabels=["Low Risk", "High Risk"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Save confusion matrix image
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches='tight')

plt.show()

print("\nConfusion matrix saved as 'confusion_matrix.png'")

# =========================
# 8. SHAP EXPLAINABILITY
# =========================

# SHAP TreeExplainer for Random Forest
explainer = shap.TreeExplainer(rf_model)

# Compute SHAP values
shap_values = explainer.shap_values(X_test)

# ============================================================
# 9. SHAP SUMMARY PLOT (GLOBAL EXPLANATION)
# ============================================================

print("\nGenerating SHAP Summary Plot...")

# For binary classification:
# shap_values[1] corresponds to class 1 (High Risk)

plt.figure()

shap.summary_plot(
    shap_values[:, :, 1],
    X_test,
    show=False
)

# Save summary plot
plt.savefig("shap_summary_plot.png", dpi=300, bbox_inches='tight')

plt.show()

print("SHAP summary plot saved as 'shap_summary_plot.png'")

# ============================================================
# 10. SHAP WATERFALL PLOT (INDIVIDUAL EXPLANATION)
# ============================================================

# Select one test sample
sample_index = 0

print("\nGenerating SHAP Waterfall Plot...")

# Create SHAP Explanation object
explanation = shap.Explanation(
    values=shap_values[:, :, 1][sample_index],
    base_values=explainer.expected_value[1],
    data=X_test.iloc[sample_index],
    feature_names=X_test.columns
)

# Waterfall Plot
plt.figure()

shap.plots.waterfall(
    explanation,
    max_display=10,
    show=False
)

plt.savefig("shap_waterfall_plot.png", dpi=300, bbox_inches='tight')

plt.show()

print("SHAP waterfall plot saved as 'shap_waterfall_plot.png'")

# =========================
# 11. FEATURE IMPORTANCE
# =========================

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(feature_importance)

# =========================
# 12. FINAL PREDICTION EXAMPLE
# =========================

sample_case = X_test.iloc[[0]]

prediction = rf_model.predict(sample_case)[0]

print("\n===== SAMPLE PREDICTION =====")

if prediction == 1:
    print("Predicted Risk Level: HIGH-RISK CASE")
else:
    print("Predicted Risk Level: LOW-RISK CASE")

print("\nSample Case Details:")
print(sample_case)

# ============================================================
# END OF PROJECT
# ============================================================