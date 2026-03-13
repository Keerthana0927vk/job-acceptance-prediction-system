import pandas as pd
from sqlalchemy import create_engine

# Load feature engineered dataset
df = pd.read_csv("data/job_acceptance_feature_engineered.csv")

# MySQL connection
engine = create_engine(
    "mysql+pymysql://root:Keerthana7886%40@localhost/job_acceptance_db"
)

# Store dataset into MySQL table
df.to_sql(
    name="candidate_placement_data",
    con=engine,
    if_exists="replace",
    index=False
)

print("Dataset successfully stored in MySQL")