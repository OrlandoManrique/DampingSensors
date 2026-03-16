# %%
# === Integrate quality test results into flattened datasets ===

from pathlib import Path
import pandas as pd

# %%
# --- 1. Define folders ---

BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "csv_data"

# Load all existing datasets
df_test = pd.read_csv(CSV_DIR / "test.csv")
df_sample = pd.read_csv(CSV_DIR / "samples.csv")
df_channel_data = pd.read_csv(CSV_DIR / "channel_data.csv")
df_channel_stats = pd.read_csv(CSV_DIR / "channel_stats.csv")

# Load new quality results
df_results = pd.read_csv(CSV_DIR / "test_results.csv", sep=";")


print("Data loaded successfully\n")

# %%
# --- 2. Inspect columns (optional) ---
print("Columns in test_results:")
print(df_results.columns.tolist(), "\n")

# %%
# --- 3. Filter out any tests not present in test_results ---

valid_ids = set(df_results["test_id"])
print(f"Keeping {len(valid_ids)} valid test IDs found in test_results.csv")

df_test = df_test[df_test["test_id"].isin(valid_ids)].reset_index(drop=True)
df_sample = df_sample[df_sample["test_id"].isin(valid_ids)].reset_index(drop=True)
df_channel_data = df_channel_data[df_channel_data["test_id"].isin(valid_ids)].reset_index(drop=True)
df_channel_stats = df_channel_stats[df_channel_stats["test_id"].isin(valid_ids)].reset_index(drop=True)

print("Removed unmatched test IDs from all tables\n")

# %%
# --- 4. Map position/side to column names in test_results ---

# Example expected column mapping
position_side_map = {
    ("front", "left"): "front_left",
    ("front", "right"): "front_right",
    ("rear", "left"): "rear_left",
    ("rear", "right"): "rear_right"
}

# Prepare a list to store the matched "passed" values
passed_values = []

for _, row in df_channel_stats.iterrows():
    tid = row["test_id"]
    pos = row["position"]
    side = row["side"]
    col = position_side_map.get((pos, side))

    if col and tid in valid_ids:
        # Get the corresponding test result (0, 1, or 2)
        result_value = df_results.loc[df_results["test_id"] == tid, col].values[0]
        passed_values.append(result_value)
    else:
        passed_values.append(None)  # Safety fallback

df_channel_stats["passed"] = passed_values

print("Added 'passed' column to channel_stats table\n")

# %%
# --- 5. Save cleaned, integrated data ---

df_test.to_csv(CSV_DIR / "test_clean.csv", index=False)
df_sample.to_csv(CSV_DIR / "samples_clean.csv", index=False)
df_channel_data.to_csv(CSV_DIR / "channel_data_clean.csv", index=False)
df_channel_stats.to_csv(CSV_DIR / "channel_stats_clean.csv", index=False)

print("Integration complete — cleaned files exported to /csv_data/")
print(f"Final rows: test={len(df_test)}, samples={len(df_sample)}, channel_data={len(df_channel_data)}, channel_stats={len(df_channel_stats)}")

# %%
