# %%
# Setup script to flatten JSON files into CSVs

from pathlib import Path
import json
import pandas as pd

# %%
# Base directory = location of this script
BASE_DIR = Path(__file__).resolve().parent
JSON_DIR = BASE_DIR / "json_data"
CSV_DIR = BASE_DIR / "csv_data"

# Create output folder if it doesn't exist
CSV_DIR.mkdir(parents=True, exist_ok=True)

# %%
# Global DataFrames (we append to these)
df_test = []
df_sample = []
df_channel_data = []

for json_file in JSON_DIR.glob("*.json"):
    with json_file.open("r") as file:
        data = json.load(file)

    # Extract test ID and metadata
    test_info = data["test_info"]
    metadata = data["metadata"]
    plot_data = data["plot_data"]
    test_id = test_info["id"]

    # ---- 1) Test table row ----
    df_test.append({
        "test_id": test_id,
        "name": test_info["name"],
        "creation_date": test_info["creation_date"],
        "data_size": test_info["data_size"],
        "sample_count": metadata["sample_count"],
        "extraction_time": metadata["extraction_time"]
    })

    # ---- 2) Samples table rows ----
    samples = plot_data["sample"]
    for sample_id in samples:
        df_sample.append({
            "test_id": test_id,
            "sample_id": sample_id
        })

    # ---- 3) Channel data rows ----
    for position in ["front", "rear"]:
        for side in ["left", "right"]:
            values = plot_data[position][side]
            for sample_id, value in zip(samples, values):
                df_channel_data.append({
                    "test_id": test_id,
                    "sample_id": sample_id,
                    "position": position,
                    "side": side,
                    "value": value
                })

# %%
# Convert lists → DataFrames
df_test = pd.DataFrame(df_test)
df_sample = pd.DataFrame(df_sample)
df_channel_data = pd.DataFrame(df_channel_data)

# %%
# ---- 4) Channel statistics table ----
df_channel_stats = (
    df_channel_data
    .groupby(["test_id", "position", "side"], as_index=False)
    .agg(
        count=("value", "count"),
        min_value=("value", "min"),
        max_value=("value", "max"),
        mean_value=("value", "mean")
    )
)

# %%
# ---- 5) Sort DataFrames before exporting ----
df_test = df_test.sort_values(by="test_id").reset_index(drop=True)
df_sample = df_sample.sort_values(by=["test_id", "sample_id"]).reset_index(drop=True)
df_channel_data = df_channel_data.sort_values(by=["test_id", "sample_id", "position", "side"]).reset_index(drop=True)
df_channel_stats = df_channel_stats.sort_values(by=["test_id", "position", "side"]).reset_index(drop=True)

# %%
# ---- 6) Export master CSVs to /csv_data ----
df_test.to_csv(CSV_DIR / "test.csv", index=False)
df_sample.to_csv(CSV_DIR / "samples.csv", index=False)
df_channel_data.to_csv(CSV_DIR / "channel_data.csv", index=False)
df_channel_stats.to_csv(CSV_DIR / "channel_stats.csv", index=False)

print("Flatten complete — files exported to /csv_data/")
print(f"Tests: {len(df_test)}")
print(f"Samples: {len(df_sample)}")
print(f"Channel rows: {len(df_channel_data)}")
print(f"Stats rows: {len(df_channel_stats)}")
