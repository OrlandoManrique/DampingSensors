# %%
# === Verification and Data Quality Script ===
# Checks structure, counts, and statistical consistency across flattened CSVs

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# %%
# --- 1. Load flattened CSVs ---

BASE_DIR = Path(__file__).resolve().parent

print("📂 Loading flattened datasets...\n")

df_test = pd.read_csv(BASE_DIR / "test.csv")
df_sample = pd.read_csv(BASE_DIR / "samples.csv")
df_channel_data = pd.read_csv(BASE_DIR / "channel_data.csv")
df_channel_stats = pd.read_csv(BASE_DIR / "channel_stats.csv")

print("✅ CSVs loaded successfully.\n")

# %%
# --- 2. Quick structure summary ---

print(f"Tests table: {df_test.shape[0]} rows, {df_test.shape[1]} columns")
print(f"Samples table: {df_sample.shape[0]} rows")
print(f"Channel data table: {df_channel_data.shape[0]} rows")
print(f"Channel stats table: {df_channel_stats.shape[0]} rows\n")

print("Data types in 'test' table:")
print(df_test.dtypes, "\n")

# %%
# --- 3. Verify ID ordering and uniqueness ---

sorted_ids = sorted(df_test['test_id'].unique())
print(f"Unique test IDs (sorted numerically): {sorted_ids}\n")

# Check duplicates
if df_test['test_id'].duplicated().any():
    print("⚠️  Warning: duplicate test_id values found in df_test.\n")
else:
    print("✅ All test_id values are unique.\n")

# %%
# --- 4. Validate sample counts per test ---

print("🔍 Checking sample count consistency...")

sample_counts = (
    df_sample.groupby("test_id")["sample_id"]
    .count()
    .reset_index(name="actual_sample_count")
)

df_merge = df_test.merge(sample_counts, on="test_id", how="left")

df_merge["count_match"] = df_merge["sample_count"] == df_merge["actual_sample_count"]

mismatch = df_merge.loc[~df_merge["count_match"]]

if len(mismatch) == 0:
    print("✅ All tests have matching sample counts.\n")
else:
    print("⚠️ Mismatch found in sample counts:")
    print(mismatch[["test_id", "sample_count", "actual_sample_count"]])

# %%
# --- 5. Validate aggregate stats match raw data ---

print("🔍 Validating one sample of channel stats against raw data...")

# Pick one example test/channel combination
example_row = df_channel_stats.iloc[0]
t_id = example_row.test_id
pos = example_row.position
side = example_row.side

subset = df_channel_data[
    (df_channel_data.test_id == t_id)
    & (df_channel_data.position == pos)
    & (df_channel_data.side == side)
]

recomputed_mean = subset["value"].mean()
stored_mean = example_row.mean_value

print(f"Test {t_id} - {pos}-{side}")
print(f"Stored mean:     {stored_mean:.6f}")
print(f"Recomputed mean: {recomputed_mean:.6f}")
if abs(stored_mean - recomputed_mean) < 1e-6:
    print("✅ Stats match perfectly.\n")
else:
    print("⚠️  Difference detected in mean values!\n")

# %%
# --- 6. Visualization: average mean values across channels ---

mean_plot = (
    df_channel_stats
    .pivot_table(index=["position", "side"], values="mean_value", aggfunc="mean")
    .sort_values("mean_value", ascending=False)
)

mean_plot.plot(kind="bar", legend=False, color="steelblue")
plt.title("Average Channel Mean Values Across All Tests")
plt.ylabel("Mean Value")
plt.xlabel("Channel (Position & Side)")
plt.tight_layout()
plt.show()

# %%
print("✅ Verification completed successfully.")

# %%
