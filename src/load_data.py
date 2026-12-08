import pandas as pd

df = pd.read_csv("data/tox21.csv")

print("="*50)
print("First 5 Rows")
print("="*50)
print(df.head())

print("\nShape :", df.shape)

print("\nColumns :")
print(df.columns.tolist())

print("\nData Types :")
print(df.dtypes)

print("\nMissing Values :")
print(df.isnull().sum())