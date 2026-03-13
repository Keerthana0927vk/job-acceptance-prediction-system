import pandas as pd

df = pd.read_csv("data/HR_Job_Placement_dataset.csv")

df = df.drop_duplicates()

# Experience Category
df['experience_category'] = pd.cut(
    df['years_of_experience'],
    bins=[-1,1,3,10],
    labels=['fresher','junior','senior']
)
#Academic Performance Band
df['academic_band'] = pd.cut(
    df['degree_percentage'],
    bins=[0,60,75,100],
    labels=['average','good','excellent']
)
#Skills Match Category
df['skills_match_level'] = pd.cut(
    df['skills_match_percentage'],
    bins=[0,60,80,100],
    labels=['low','medium','high']
)
#Interview Performance Category
df['interview_performance'] = pd.cut(
    df['technical_score'],
    bins=[0,60,80,100],
    labels=['poor','average','strong']
)
#Save featured engineered dataset
df.to_csv("data/job_acceptance_feature_engineered.csv", index=False)

print("Feature Engineering Completed")