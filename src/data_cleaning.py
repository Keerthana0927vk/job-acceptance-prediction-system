import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/HR_Job_Placement_dataset.csv")

print("Original Shape:", df.shape)

# Remove duplicate rows
df = df.drop_duplicates()

print("Shape After Removing Duplicates:", df.shape)
# Remove extra spaces from categorical columns
df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

# Standardize lowercase
df = df.apply(lambda x: x.str.lower() if x.dtype == "object" else x)
print("\nCleaned Unique Values:")

categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].unique())

# ---------- Handle Missing Values ----------

# Numerical columns
num_cols = df.select_dtypes(include=['int64','float64']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Categorical columns
cat_cols = df.select_dtypes(include='object').columns

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after cleaning:")
print(df.isnull().sum())