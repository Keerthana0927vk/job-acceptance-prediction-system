import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load dataset
df = pd.read_csv("data/job_acceptance_feature_engineered.csv")

# Load trained ML components
model = joblib.load("models/job_acceptance_model.pkl")
encoders = joblib.load("models/label_encoders.pkl")
scaler = joblib.load("models/scaler.pkl")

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

st.header("🎯 Candidate Job Acceptance Prediction")

st.write("Enter candidate details to predict job acceptance.")

age = st.number_input("Age", min_value=21, max_value=60, value=25)
gender = st.selectbox("Gender", df["gender"].unique())

ssc_percentage = st.number_input("SSC Percentage", 0.0, 100.0, 70.0)
hsc_percentage = st.number_input("HSC Percentage", 0.0, 100.0, 70.0)
degree_percentage = st.number_input("Degree Percentage", 0.0, 100.0, 70.0)

degree_specialization = st.selectbox(
    "Degree Specialization",
    df["degree_specialization"].unique()
)

technical_score = st.number_input("Technical Score", 0.0, 100.0, 70.0)
aptitude_score = st.number_input("Aptitude Score", 0.0, 100.0, 70.0)
communication_score = st.number_input("Communication Score", 0.0, 100.0, 70.0)

skills_match_percentage = st.number_input(
    "Skills Match Percentage", 0.0, 100.0, 70.0
)

certifications_count = st.number_input(
    "Certifications Count", min_value=0, max_value=20, value=2
)

years_of_experience = st.number_input(
    "Years of Experience", min_value=0, max_value=20, value=1
)

company_tier = st.selectbox(
    "Company Tier",
    df["company_tier"].unique()
)

job_role_match = st.selectbox(
    "Job Role Match",
    df["job_role_match"].unique()
)

competition_level = st.selectbox(
    "Competition Level",
    df["competition_level"].unique()
)

internship_experience = st.selectbox(
    "Internship Experience",
    df["internship_experience"].unique()
)

career_switch_willingness = st.selectbox(
    "Career Switch Willingness",
    df["career_switch_willingness"].unique()
)

relevant_experience = st.selectbox(
    "Relevant Experience",
    df["relevant_experience"].unique()
)

bond_requirement = st.selectbox(
    "Bond Requirement",
    df["bond_requirement"].unique()
)

layoff_history = st.selectbox(
    "Layoff History",
    df["layoff_history"].unique()
)

relocation_willingness = st.selectbox(
    "Relocation Willingness",
    df["relocation_willingness"].unique()
)

previous_ctc_lpa = st.number_input(
    "Previous CTC (LPA)", min_value=0.0, value=5.0
)

expected_ctc_lpa = st.number_input(
    "Expected CTC (LPA)", min_value=0.0, value=7.0
)

notice_period_days = st.number_input(
    "Notice Period (Days)", min_value=0, max_value=180, value=30
)

employment_gap_months = st.number_input(
    "Employment Gap (Months)", min_value=0, max_value=60, value=0
)

# Prediction button
if st.button("🔮 Predict Job Acceptance"):

    # Create candidate data
    candidate = pd.DataFrame([{
        "age_years": age,
        "gender": gender,
        "ssc_percentage": ssc_percentage,
        "hsc_percentage": hsc_percentage,
        "degree_percentage": degree_percentage,
        "degree_specialization": degree_specialization,
        "technical_score": technical_score,
        "aptitude_score": aptitude_score,
        "communication_score": communication_score,
        "skills_match_percentage": skills_match_percentage,
        "certifications_count": certifications_count,
        "internship_experience": internship_experience,
        "years_of_experience": years_of_experience,
        "career_switch_willingness": career_switch_willingness,
        "relevant_experience": relevant_experience,
        "previous_ctc_lpa": previous_ctc_lpa,
        "expected_ctc_lpa": expected_ctc_lpa,
        "company_tier": company_tier,
        "job_role_match": job_role_match,
        "competition_level": competition_level,
        "bond_requirement": bond_requirement,
        "notice_period_days": notice_period_days,
        "layoff_history": layoff_history,
        "employment_gap_months": employment_gap_months,
        "relocation_willingness": relocation_willingness
    }])

    # Create engineered features
    candidate["experience_category"] = pd.cut(
        candidate["years_of_experience"],
        bins=[-1, 1, 3, 10],
        labels=["fresher", "junior", "senior"]
    )

    candidate["academic_band"] = pd.cut(
        candidate["degree_percentage"],
        bins=[0, 60, 75, 100],
        labels=["average", "good", "excellent"]
    )

    candidate["skills_match_level"] = pd.cut(
        candidate["skills_match_percentage"],
        bins=[0, 60, 80, 100],
        labels=["low", "medium", "high"]
    )

    candidate["interview_performance"] = pd.cut(
        candidate["technical_score"],
        bins=[0, 60, 80, 100],
        labels=["poor", "average", "strong"]
    )

    # Convert categorical values to strings
    categorical_cols = candidate.select_dtypes(include="object").columns

    for col in categorical_cols:
        candidate[col] = candidate[col].astype(str)

    # Convert engineered categorical columns to strings
    engineered_cols = [
        "experience_category",
        "academic_band",
        "skills_match_level",
        "interview_performance"
    ]

    for col in engineered_cols:
        candidate[col] = candidate[col].astype(str)

    # Encode using saved encoders
    for col, encoder in encoders.items():
        candidate[col] = encoder.transform(candidate[col])

    # Arrange features in same order as training
    candidate = candidate[df.drop("status", axis=1).columns]

    # Scale
    candidate_scaled = scaler.transform(candidate)

    # Prediction
    prediction = model.predict(candidate_scaled)[0]
    probability = model.predict_proba(candidate_scaled)[0][1]

    # Display result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 Job Accepted")
        risk = "Low Risk"
    else:
        st.error("❌ Job Rejected")
        risk = "High Risk"

    st.metric(
        "Acceptance Probability",
        f"{probability * 100:.2f}%"
    )

    st.info(f"Risk Level: {risk}")