# Import libraries
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/HR_Job_Placement_dataset.csv")

# Show first 5 rows
print(df.head())
# Dataset shape
print("Dataset Shape:", df.shape)

# Column names
print("Columns:", df.columns)

# Data types
print(df.dtypes)

# Missing values
print("Missing Values:\n", df.isnull().sum())
#Data understanding
# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Unique values in categorical columns
print("\nUnique values in categorical columns:")
categorical_cols = df.select_dtypes(include='object').columns

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].unique())