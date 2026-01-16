import pandas as pd
df = pd.read_csv("test.csv")
df = df.sort_values("test_id")
print(df.head(10))
