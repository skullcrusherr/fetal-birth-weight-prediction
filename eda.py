import pandas as pd

df = pd.read_csv("baby-weights-dataset.csv")

print(df.shape)
print(df.head())
print(df.info())