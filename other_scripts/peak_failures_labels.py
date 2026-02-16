import pandas as pd

# ---- LOAD FILES ----
df_fail = pd.read_csv(r"C:\Users\ormo1\Documents\Sensors-data\csv_data\peak1_failures.csv")
df_labels = pd.read_csv(r"C:\Users\ormo1\Documents\Sensors-data\csv_data\signal_labeled.csv")

# ---- CHECK REQUIRED COLUMNS ----
required_cols = ["test_id", "position", "side"]

for col in required_cols:
    if col not in df_fail.columns:
        raise ValueError(f"{col} not found in peak1_failures.csv")
    if col not in df_labels.columns:
        raise ValueError(f"{col} not found in signal_labeled.csv")

if "label" not in df_labels.columns:
    raise ValueError("label column not found in signal_labeled.csv")

# ---- MERGE ----
df_merged = df_fail.merge(
    df_labels[required_cols + ["label"]],
    on=required_cols,
    how="left"
)

# ---- RESULTS ----
print("Number of peak1 failures:", len(df_merged))
print("\nLabel distribution among peak1 failures:")
print(df_merged["label"].value_counts(dropna=False))

# ---- SAVE RESULT ----
output_path = r"C:\Users\ormo1\Documents\Sensors-data\csv_data\peak1_failures_with_labels.csv"
df_merged.to_csv(output_path, index=False)

print("Saved to:", output_path)
print("\nLabel distribution:")
print(df_merged["label"].value_counts(dropna=False))

# Optional: show rows where label was not found
missing = df_merged[df_merged["label"].isna()]
if len(missing) > 0:
    print("\nWARNING: Some failures not found in signal_labeled.csv:")
    print(missing)
