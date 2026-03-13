Job Acceptance Prediction System
Project Overview

The Job Acceptance Prediction System is a machine learning project designed to analyze candidate placement data and predict whether a candidate will accept a job offer. Recruitment teams often face challenges when candidates reject offers after selection. This project helps identify factors influencing job acceptance and provides data-driven insights to improve recruitment strategies.

Problem Statement

Recruitment teams manage large volumes of candidate data including academic performance, skills, work experience, and interview outcomes. However, not all selected candidates accept job offers.

This project aims to:

Predict whether a candidate will accept or reject a job offer

Identify key factors influencing job acceptance

Handle real-world data challenges such as missing values and inconsistent data

Provide insights to help recruitment teams improve hiring strategies

Dataset Information

The dataset contains 50,000+ candidate records with multiple features related to:

Academic performance

Technical skills

Certifications

Internship experience

Work experience

Interview performance

Company tier

Job market competition

Placement outcome

Target Variable:

status
Placed → Job Accepted
Not Placed → Job Rejected
Tools & Technologies Used
Tool	Purpose
Python	Data analysis and machine learning
Pandas & NumPy	Data manipulation
Matplotlib & Seaborn	Data visualization
Scikit-Learn	Machine learning modeling
MySQL	Data storage
SQLAlchemy	Database connection
Streamlit	Interactive dashboard
Project Workflow
1 Data Understanding

Initial exploration of the dataset including:

Dataset shape

Column data types

Missing value detection

Duplicate records identification

2 Data Cleaning

Data preprocessing included:

Removing duplicate records

Handling missing values

Correcting inconsistent categorical values

Normalizing categorical labels

3 Exploratory Data Analysis (EDA)

EDA was performed to identify patterns such as:

Interview score vs job placement

Skills match vs placement success

Experience vs placement probability

Company tier vs placement distribution

Competition level vs placement outcome

Correlation between numerical features

4 Feature Engineering

New features were created to enhance model performance:

Experience category (Fresher / Junior / Senior)

Academic performance band

Skills match level (Low / Medium / High)

Interview performance category

5 SQL Data Storage

The cleaned and feature-engineered dataset was stored in a MySQL database using SQLAlchemy for scalable querying and integration with analytics tools.

6 Machine Learning Model

A Logistic Regression classification model was trained to predict job acceptance.

Steps included:

Encoding categorical variables

Splitting data into training and testing sets

Training the model

Evaluating model performance

Model Performance

Accuracy achieved:

~ 85%

Evaluation metrics used:

Accuracy

Precision

Recall

F1 Score

Confusion Matrix

Streamlit Dashboard

An interactive Streamlit dashboard was developed to visualize key recruitment insights including:

Total Candidates

Placement Rate

Average Interview Score

Skills Match Percentage

Placement Distribution

Experience vs Placement Analysis

Business Insights

Key findings from the analysis:

Candidates with higher technical scores have higher placement success.

Skills match percentage strongly influences job acceptance.

Candidates with more experience show higher placement probability.

Higher competition levels reduce placement success rates.

Project Structure
job_acceptance_prediction
│
├── data
│   ├── job_acceptance_dataset.csv
│   └── job_acceptance_feature_engineered.csv
│
├── src
│   ├── data_understanding.py
│   ├── data_cleaning.py
│   ├── eda_analysis.py
│   ├── feature_engineering.py
│   ├── sql_storage.py
│   └── ml_model.py
│
├── dashboard
│   └── dashboard_app.py
│
├── sql
│   └── database_queries.sql
│
└── README.md
Future Improvements

Use advanced models like Random Forest or XGBoost

Add hyperparameter tuning

Deploy the model as a web application

Integrate real-time recruitment data

Author

Keerthana
Data Science Project – Job Acceptance Prediction System