# Run every notebook of the pipeline in its run order, each from its own folder, and stop at the first failure.
# Usage, from the project root: sensors-data/Scripts/python.exe run_pipeline.py
# The notebooks in 5_other_scripts are explorations outside the run order and are not run.
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
STAGES = [
    ("1_preprocessing", [
        "0_data_ingestion", "1_filter_signals", "2_automated_segmentation", "3_manual_segmentation",
        "4_validate_segmentation", "5_plot_segmented_signals", "6_vehicle_analysis", "7_train_test_split",
        "8_normalization", "9_peak_features", "10_dtw_features", "11_fft_features", "12_pca_dataset",
    ]),
    ("2_ml_model/1_logistic_regression", ["1_logistic_regression_raw", "2_logistic_regression_pca"]),
    ("2_ml_model/2_random_forest", ["1_random_forest_raw", "2_random_forest_pca"]),
    ("2_ml_model/3_xg_boost", ["1_xgboost_raw", "2_xgboost_pca"]),
    ("2_ml_model/4_support_vector_machine", ["1_svm_raw", "2_svm_pca"]),
    ("2_ml_model", ["5_model_comparison", "6_model_uncertainty"]),
    ("3_tolerance_window/1_original_features", ["1_decision_region", "2_window_approximations", "3_window_comparison", "4_window_uncertainty"]),
]

notebooks = [(folder, name) for folder, names in STAGES for name in names]
missing = [f"{folder}/{name}.ipynb" for folder, name in notebooks if not (ROOT / folder / f"{name}.ipynb").exists()]
if missing:
    sys.exit("missing notebooks, nothing was run:\n  " + "\n  ".join(missing))

started = time.time()
for number, (folder, name) in enumerate(notebooks, start=1):
    label = f"[{number:2d}/{len(notebooks)}] {folder}/{name}"
    print(f"{label} ...", end=" ", flush=True)
    begin = time.time()
    result = subprocess.run(
        [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", f"{name}.ipynb"],
        cwd=ROOT / folder, capture_output=True, text=True,
    )
    if result.returncode != 0:
        print("FAILED")
        print("\n".join(result.stderr.strip().splitlines()[-30:]))
        sys.exit(f"stopped at {folder}/{name}, the notebooks after it were not run")
    print(f"OK {time.time() - begin:.0f}s")

print(f"all {len(notebooks)} notebooks ran in {(time.time() - started) / 60:.1f} min")
