# 1. Imports
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Load dataset
df = pd.read_csv("data/job_acceptance_feature_engineered.csv")
df = df.drop_duplicates()

# 3. Target conversion
df["status"] = df["status"].str.lower()

df["status"] = df["status"].map({
    "placed": 1,
    "not placed": 0
})

df = df.dropna(subset=["status"])
df = df.fillna(0)

print("Dataset Shape:", df.shape)

# 4. Encode categorical columns
encoders = {}
categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    df[col] = df[col].astype(str)

    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])

    encoders[col] = encoder

# 5. Save encoders
joblib.dump(encoders, "models/label_encoders.pkl")

# 6. Features and target
X = df.drop("status", axis=1)
y = df["status"]

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "models/scaler.pkl")
# 8. Create and train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# 9. Save trained model
joblib.dump(model, "models/job_acceptance_model.pkl")

print("Model saved successfully")

# 10. Prediction
y_pred = model.predict(X_test)

# 11. Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))