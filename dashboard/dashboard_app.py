import streamlit as st
import pandas as pd

# Load dataset
df = pd.read_csv("data/job_acceptance_feature_engineered.csv")

st.title("Job Acceptance Prediction Dashboard")

# KPIs
total_candidates = len(df)
placed = df[df["status"] == "placed"].shape[0]
not_placed = df[df["status"] == "not placed"].shape[0]

placement_rate = (placed / total_candidates) * 100

avg_interview = df["technical_score"].mean()
avg_skills = df["skills_match_percentage"].mean()

st.metric("Total Candidates", total_candidates)
st.metric("Placement Rate (%)", round(placement_rate,2))
st.metric("Average Interview Score", round(avg_interview,2))
st.metric("Average Skills Match %", round(avg_skills,2))

st.subheader("Dataset Preview")
st.dataframe(df.head())

import matplotlib.pyplot as plt
import seaborn as sns
#Placement Distribution Chart
st.subheader("Placement Distribution")

fig1, ax1 = plt.subplots()
sns.countplot(x="status", data=df, ax=ax1)
st.pyplot(fig1)
#Skills Match vs Placement
st.subheader("Skills Match vs Placement")

fig2, ax2 = plt.subplots()
sns.boxplot(x="status", y="skills_match_percentage", data=df, ax=ax2)
st.pyplot(fig2)
#Experience vs Placement
st.subheader("Experience vs Placement")

fig3, ax3 = plt.subplots()
sns.boxplot(x="status", y="years_of_experience", data=df, ax=ax3)
st.pyplot(fig3)