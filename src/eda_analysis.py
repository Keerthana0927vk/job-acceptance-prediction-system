import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/HR_Job_Placement_dataset.csv")

# Remove duplicates again (safe step)
df = df.drop_duplicates()

print("Dataset shape:", df.shape)

# Placement distribution
print("\nPlacement Distribution:")
print(df['status'].value_counts())
sns.countplot(x='status', data=df)
plt.title("Job Placement Distribution")
plt.show()

# Interview score vs placement
plt.figure(figsize=(6,4))
sns.boxplot(x='status', y='technical_score', data=df)
plt.title("Technical Score vs Job Placement")
plt.show()
#Skills Match vs Placement
plt.figure(figsize=(6,4))
sns.boxplot(x='status', y='skills_match_percentage', data=df)
plt.title("Skills Match Percentage vs Placement")
plt.show()
# Experience vs Placement
plt.figure(figsize=(6,4))
sns.boxplot(x='status', y='years_of_experience', data=df)
plt.title("Experience vs Placement")
plt.show()
#Company Tier vs Placement
plt.figure(figsize=(6,4))
sns.countplot(x='company_tier', hue='status', data=df)
plt.title("Company Tier vs Placement")
plt.show()
#Competition Level Impact
plt.figure(figsize=(6,4))
sns.countplot(x='competition_level', hue='status', data=df)
plt.title("Competition Level vs Placement")
plt.show()
#Correlation Between Numeric Features
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()