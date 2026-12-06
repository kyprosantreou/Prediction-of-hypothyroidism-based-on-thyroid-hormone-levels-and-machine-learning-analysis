import os
import pandas as pd  

# Import file with data
data = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  
file_path = os.path.join(data, "hypothyroidism-negative.csv")  

# Load the data into a DataFrame
df = pd.read_csv(file_path)

# Count occurrences based on hypothyroid status and tumor status
hypothyroid_tumor_counts = df[df["target"] == "hypothyroid"]["tumor"].value_counts()
negative_tumor_counts = df[df["target"] == "negative"]["tumor"].value_counts()

# Print results
print("Hypothyroid Cases:")
print(f"Tumor T: {hypothyroid_tumor_counts.get('t', 0)}")
print(f"Tumor F: {hypothyroid_tumor_counts.get('f', 0)}\n")

print("Negative Cases:")
print(f"Tumor T: {negative_tumor_counts.get('t', 0)}")
print(f"Tumor F: {negative_tumor_counts.get('f', 0)}")

