import pandas as pd
from pathlib import Path

CSV_DIR = Path(__file__).resolve().parent / "csv_data"
df_results = pd.read_csv(CSV_DIR / "test_results.csv")

print("Raw column names:")
print(list(df_results.columns))
print("\nFirst few rows:")
print(df_results.head(3))
