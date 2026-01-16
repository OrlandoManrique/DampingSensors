from pathlib import Path
import pandas as pd

# Paths
BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "csv_data"

# Load your reference and flattened datasets
df_results = pd.read_csv(CSV_DIR / "test_results.csv", sep=";")
df_test = pd.read_csv(CSV_DIR / "test.csv")

# Normalize test_id columns (make sure they’re numeric)
df_results["test_id"] = pd.to_numeric(df_results["test_id"], errors="coerce").astype("Int64")
df_test["test_id"] = pd.to_numeric(df_test["test_id"], errors="coerce").astype("Int64")

# Find which IDs exist only in test_results
set_results = set(df_results["test_id"].dropna().astype(int))
set_flattened = set(df_test["test_id"].dropna().astype(int))

missing_in_flattened = sorted(set_results - set_flattened)
extra_in_flattened = sorted(set_flattened - set_results)

print(f"Total IDs in test_results.csv : {len(set_results)}")
print(f"Total IDs in test.csv (flattened): {len(set_flattened)}\n")

print(f"IDs present in test_results but missing in test.csv ({len(missing_in_flattened)}):")
print(missing_in_flattened, "\n")

print(f"IDs present in test.csv but not in test_results ({len(extra_in_flattened)}):")
print(extra_in_flattened, "\n")

# Optional: save the differences for auditing
#pd.DataFrame({"missing_in_flattened": missing_in_flattened}).to_csv(CSV_DIR / "missing_ids.csv", index=False)
#pd.DataFrame({"extra_in_flattened": extra_in_flattened}).to_csv(CSV_DIR / "extra_ids.csv", index=False)
#print("Saved difference lists to /csv_data/missing_ids.csv and /csv_data/extra_ids.csv")
