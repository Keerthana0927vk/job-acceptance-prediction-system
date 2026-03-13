import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
df = pd.read_csv("data/HR_Job_Placement_dataset.csv")

df = df.drop_duplicates()

df["status"] = df["status"].str.lower()

df["status"] = df["status"].map({
    "placed":1,
    "not placed":0
})

df = df.dropna(subset=["status"])
df = df.fillna(0)
print("Dataset Shape:", df.shape)
df = df.astype({col: "str" for col in df.select_dtypes(include="object").columns})

# Encode Categorical Features
le = LabelEncoder()

categorical_cols = df.select_dtypes(include='object').columns

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# Define Features and Target
X = df.drop("status", axis=1)
y = df["status"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))