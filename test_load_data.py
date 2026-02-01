import pandas as pd

file_path = r"data\raw\data.csv"


df = pd.read_csv(file_path)

print(df.columns)
print(df.head())
