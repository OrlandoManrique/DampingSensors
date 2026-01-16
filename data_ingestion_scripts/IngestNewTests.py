# %%
# === Incremental ingestion for new JSON test data ===

from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
NEW_DIR = BASE_DIR / "new_json_data"
CSV_DIR = BASE_DIR / "csv_data"

# Load existing tables
df_test = pd.read_csv(CSV_DIR / "test_clean.csv")
df_sample = pd.read_csv(CSV_DIR / "samples_clean.csv")
df_channel_data = pd.read_csv(CSV_DIR / "channel_data_clean.csv")
df_channel_stats = pd.read_csv(CSV_DIR / "channel_stats_clean.csv")
df_results = pd.read_csv(CSV_DIR / "test_results.csv", sep=";")

# Normalize column names
df_results.columns = [c.strip().lower() for c in df_results.columns]

# Helper mapping
pos_side_to_col = {
    ("front","left"): "front_left",
    ("front","right"): "front_right",
    ("rear","left"): "rear_left",
    ("rear","right"): "rear_right"
}

# %%
new_files = list(NEW_DIR.glob("*.json"))
print(f"Found {len(new_files)} new test files.")

for json_file in new_files:
    test_id = int(json_file.stem.split("_")[1])

    # Safety check: already integrated?
    if test_id in df_test["test_id"].values:
        print(f"Skipping existing test_id {test_id}")
        continue

    # Open JSON
    with json_file.open("r") as f:
        data = json.load(f)

    # Infer sample count
    sample_count = len(data["rear"]["left"])  # any channel

    # --- Build sample rows
    df_sample_new = pd.DataFrame({
        "test_id": test_id,
        "sample_id": np.arange(sample_count)
    })

    # --- Build channel_data rows
    rows = []
    for position in ["front","rear"]:
        for side in ["left","right"]:
            values = data[position][side]
            for sample_id, value in enumerate(values):
                rows.append({
                    "test_id": test_id,
                    "sample_id": sample_id,
                    "position": position,
                    "side": side,
                    "value": value
                })
    df_channel_data_new = pd.DataFrame(rows)

    # --- Build channel_stats rows
    stats_rows = []
    for position in ["front","rear"]:
        for side in ["left","right"]:
            values = data[position][side]
            stats_rows.append({
                "test_id": test_id,
                "position": position,
                "side": side,
                "count": len(values),
                "min_value": min(values),
                "max_value": max(values),
                "mean_value": sum(values)/len(values)
            })
    df_channel_stats_new = pd.DataFrame(stats_rows)

    # --- Merge passed column SAFELY
    if test_id not in df_results["test_id"].values:
        print(f"⚠️  Skipping test_id {test_id}: no test_results entry found.")
        continue  # skip ingestion

    passed_map = df_results.set_index("test_id").loc[test_id]
    for (pos,side), col in pos_side_to_col.items():
        df_channel_stats_new.loc[
            (df_channel_stats_new.position==pos) &
            (df_channel_stats_new.side==side),
            "passed"
        ] = passed_map[col]

    # --- Append minimal row into df_test
    df_test = pd.concat([
        df_test,
        pd.DataFrame({
            "test_id": [test_id],
            "sample_count": [sample_count]
        })
    ], ignore_index=True)

    # Append new blocks
    df_sample = pd.concat([df_sample, df_sample_new], ignore_index=True)
    df_channel_data = pd.concat([df_channel_data, df_channel_data_new], ignore_index=True)
    df_channel_stats = pd.concat([df_channel_stats, df_channel_stats_new], ignore_index=True)

# %%
# Resort tables
df_test = df_test.sort_values("test_id").reset_index(drop=True)
df_sample = df_sample.sort_values(["test_id","sample_id"]).reset_index(drop=True)
df_channel_data = df_channel_data.sort_values(["test_id","sample_id","position","side"]).reset_index(drop=True)
df_channel_stats = df_channel_stats.sort_values(["test_id","position","side"]).reset_index(drop=True)

# Export
df_test.to_csv(CSV_DIR / "test_clean.csv", index=False)
df_sample.to_csv(CSV_DIR / "samples_clean.csv", index=False)
df_channel_data.to_csv(CSV_DIR / "channel_data_clean.csv", index=False)
df_channel_stats.to_csv(CSV_DIR / "channel_stats_clean.csv", index=False)

print("✅ New tests successfully integrated.")

# %%
