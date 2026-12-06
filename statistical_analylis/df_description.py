import os
import pandas as pd

# Import file with data
data = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Build the full file path
file_path = os.path.join(data, "hypothyroidism-negative.csv")

# Load the data into a DataFrame
df = pd.read_csv(file_path)

specific_hyper = df[["age", "TSH", "T3", "TT4", "T4U", "FTI", "target"]]

new_df = specific_hyper.copy()


print(f"Dataset head:\n{new_df.head()}\n")

print(f"Dataset tail:\n{new_df.tail()}")
print(f"Dataset shape:\n{new_df.shape}")

# Count missing values per feature
missing_per_feature = new_df.isnull().sum()
print("Missing values per feature:\n",missing_per_feature)

# Count missing values per sample
missing_per_sample = new_df.isnull().sum(axis=1)
print("Missing values per sample:\n", missing_per_sample)

missing_percentage = (new_df.isnull().sum() / len(df)) * 100
print("Percentage of missing values per feature:\n", missing_percentage.round(2))
