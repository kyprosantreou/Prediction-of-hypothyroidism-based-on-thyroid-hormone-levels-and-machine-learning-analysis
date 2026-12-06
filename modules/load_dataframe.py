import os
import pandas as pd

def load_data():
    # Import file with data
    data = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Build the full file path
    file_path = os.path.join(data, "hypo3.csv")

    # Load the data into a DataFrame
    df = pd.read_csv(file_path)

    # Select relevant columns
    new_df = df[["sex", "age", "TSH", "T3", "TT4", "T4U", "target"]]

    new_df =  new_df.dropna(subset=['sex'])
    new_df = pd.get_dummies(new_df, columns=['sex'], drop_first=False)

    return new_df
