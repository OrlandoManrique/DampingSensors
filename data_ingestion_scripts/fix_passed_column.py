import pandas as pd
from pathlib import Path

# Base directory = location of this script
BASE_DIR = Path(__file__).resolve().parent

# Path to your CSV
CSV_PATH = BASE_DIR / "csv_data" / "final_dataset" / "channel_stats_clean.csv"

# Output (overwrite or create a new file)
OUTPUT_PATH = BASE_DIR / "csv_data" / "final_dataset" / "channel_stats_clean_fixed.csv"

# Load CSV
df = pd.read_csv(CSV_PATH)

# Convert "passed" column to integer (remove decimal part)
df["passed"] = df["passed"].astype(int)

# Save
df.to_csv(OUTPUT_PATH, index=False)

print("Conversion complete!")
print("Saved:", OUTPUT_PATH)
