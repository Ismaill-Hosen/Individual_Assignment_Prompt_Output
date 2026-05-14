

  """
  //Native Prompt//
  Create a machine learning model for legal aid risk assessment and explain the result.
  """




import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dataset

data = {
    'Age': [25, 45, 30, 50, 22, 40, 35, 28, 60, 32],
    'Monthly_Income': [1200, 5000, 1800, 7000, 1000, 4500, 3000, 1500, 8000, 2200],
    'Employment_Status': ['Unemployed', 'Employed', 'Unemployed', 'Employed',
                          'Unemployed', 'Employed', 'Employed', 'Unemployed',
                          'Employed', 'Unemployed'],
    'Previous_Cases': [2, 0, 1, 0, 3, 1, 0, 2, 0, 1],
    'Family_Size': [5, 3, 4, 2, 6, 3, 4, 5, 2, 4],
    'Urgency_Level': [9, 2, 8, 1, 10, 4, 3, 8, 1, 7],
    'Criminal_Record': ['Yes', 'No', 'No', 'No', 'Yes',
                        'No', 'No', 'Yes', 'No', 'Yes'],
    'Risk_Level': ['High', 'Low', 'High', 'Low', 'High',
                   'Low', 'Low', 'High', 'Low', 'High']
}

# Create DataFrame

df = pd.DataFrame(data)

# Encode categorical variables

le = LabelEncoder()

for col in ['Employment_Status', 'Criminal_Record', 'Risk_Level']:
    df[col] = le.fit_transform(df[col])

# Features and target

X = df.drop('Risk_Level', axis=1)
y = df['Risk_Level']

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Prediction

y_pred = model.predict(X_test)

# Evaluation

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

