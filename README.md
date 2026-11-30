# Data-driven Estimation of Multidimensional Tolerance Windows for Automotive Damper Performance Using Machine Learning

This project turns the visual, expert-based assessment of vehicle bump tests into a numerical and reproducible acceptance criterion for automotive dampers.

It reads the raw acceleration signal of every wheel, isolates the damper response, describes each signal with ten features, trains classifiers that separate good from defective dampers, and derives a **multidimensional tolerance window** from a logistic regression: an explicit rule, written in the original feature units, that says whether a signal passes.

The project is a sequence of Jupyter notebooks. One script, `run_pipeline.py`, runs them all in order.

## Background

In a bump test, a vehicle is driven at low speed over two raised platforms, first with the front axle and then with the rear axle. An accelerometer at each wheel records the vertical acceleration while the wheel crosses the platform.

A healthy response looks like the letter **"M"**:

- two peaks, **p1** and **p2**, where p2 is the global maximum
- a valley between them
- a decaying **cool-down** zone after p2 that returns to the baseline

Usually an experienced operator looks at this curve and decides whether the damper is acceptable. That decision is subjective, hard to standardize across operators, and does not scale. This project learns the decision from labeled signals and then expresses it as limits on measurable features.

**Labels:** `1` = good (the positive class), `0` = defective.

## How it works

1. **Ingestion.** Each JSON file holds one test with four signals, one per wheel. All tests are flattened into one table.
2. **Filtering.** Only the signals that passed a visual quality check are kept. The keep list also holds the label of every signal.
3. **Segmentation.** An algorithm finds p2 and p1 and cuts each signal around the complete M-shape and its cool-down, without the baseline noise before and after it. Where the automatic cut is not good enough, a hand cut replaces it.
4. **Vehicles and split.** Each test is assigned to a vehicle. The signals are split into train (80%) and test (20%) **by vehicle**, so no car appears in both. The train signals are further split into 5 cross-validation folds, also by vehicle. Both splits are stratified by label.
5. **Normalization.** Each segment is resampled to 100 points and divided by its area, so signals are compared by their shape rather than by their length or amplitude.
6. **Features.** Ten features per signal: 2 peak features, 4 DTW features and 4 FFT features (see [The ten features](#the-ten-features)).
7. **PCA dataset.** The features are standardized and rotated into 10 principal components. Both steps are fitted on the train signals only.
8. **Models.** Logistic regression, random forest, XGBoost and SVM are tuned with cross-validation, each on the raw features and on the principal components, and evaluated once on the test set.
9. **Tolerance window.** The decision boundary of the logistic regression on the standardized features is written in the original feature units and limited to the train range of every feature. Three per-feature min–max windows approximate it, and all windows are scored on the train and test signals.
10. **Uncertainty.** A bootstrap over vehicles gives 95% intervals for the test scores of every model and window, paired comparisons between them, and intervals for the coefficients of the window (see [Uncertainty analysis](#uncertainty-analysis)).

## Data

|                |                                                               |
| -------------- | ------------------------------------------------------------- |
| Measurement    | vertical acceleration (m/s²) at 100 Hz, one signal per wheel |
| Tests ingested | 718 JSON files                                                |
| Tests kept     | 616 tests, i.e. 2464 signals                                  |
| Labels         | 1152 good, 1312 defective                                     |
| Train set      | 1972 signals from 77 vehicles                                 |
| Test set       | 492 signals from 17 vehicles                                  |

A signal is identified by three columns: `test_id`, `position` (`front` / `rear`) and `side` (`left` / `right`).

Each JSON file (`test_<id>_data.json`) has this structure:

```text
test_info   id, name (contains the vehicle name), creation_date, data_size
plot_data   front: left, right    rear: left, right    (acceleration values)
            sample                                     (sample index)
metadata    extraction_time, sample_count, channels
```

## The ten features

| Group | Feature                     | What it measures                                                                                                    |
| ----- | --------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Peak  | `p1_exists`               | 1 if a valid first peak is found, 0 otherwise                                                                       |
| Peak  | `p1_ratio`                | how far the valley between p1 and p2 drops below p1, in %: (1 − valley / p1) × 100. Set to 0 when there is no p1. |
| DTW   | `cost_good`, `cost_bad` | dynamic time warping cost between the signal and the good / defective barycenter. Lower means a more similar shape. |
| DTW   | `path_good`, `path_bad` | length of the warping path to each barycenter. Longer means more stretching in time was needed to align the two.    |
| FFT   | `MSE_good`, `MAE_good`  | mean squared / absolute error between the cool-down spectrum of the signal and that of the good barycenter          |
| FFT   | `MSE_bad`, `MAE_bad`    | the same against the defective barycenter                                                                           |

**How p1 is found** (the same rule in segmentation and in the peak features):

1. Find the peaks with a prominence of at least 8% of the signal maximum.
2. Keep those left of p2 and lower than p2, at most 20% of the raw recording length before p2, and at least half as tall as p2.
3. Take the most prominent of them.

If no peak qualifies, segmentation uses the highest point before p2 as its landmark, while the peak features set `p1_exists = 0` and `p1_ratio = 0`. The peak features are computed on the segmented signals, before normalization.

**Barycenters.** For each class, a representative signal is computed from the normalized train signals with DTW barycenter averaging (DBA, `dtaidistance`). The start is the medoid of 50 randomly chosen signals (seed 42). Every signal is then compared with both barycenters.

**FFT features.** For every normalized signal and for both barycenters:

1. Take the cool-down, from p2 to the end of the segment.
2. Resample it to 50 samples and remove its mean.
3. Take the FFT amplitude spectrum (no window). This gives harmonics 0 to 25.
4. Compare the spectrum of the signal with that of each barycenter over harmonics 0 to 12.

Harmonic *k* means *k* oscillation cycles over the cool-down. The bins are harmonics, not Hz, because normalization gives every signal its own time scale.

## Models

There are 8 model configurations: 4 families × 2 input spaces (raw features or principal components).

| Family folder                | Notebooks                                                                                    | Model inspection                                                                 |
| ---------------------------- | -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `1_logistic_regression`    | `1_logistic_regression_raw`, `2_logistic_regression_pca` | weights, with the bias first. In PCA space they are traced back to the features. |
| `2_random_forest`          | `1_random_forest_raw`, `2_random_forest_pca`                                             | impurity importance                                                              |
| `3_xg_boost`               | `1_xgboost_raw`, `2_xgboost_pca`                                                         | gain importance                                                                  |
| `4_support_vector_machine` | `1_svm_raw`, `2_svm_pca`                                                                 | permutation importance on the test set                                           |

Every model notebook follows the same steps:

1. Load the train and test features and the cross-validation folds.
2. Run a grid search (`GridSearchCV` with `PredefinedSplit` on the 5 vehicle-grouped folds), scored by ROC-AUC.
3. Report the cross-validation metrics of the selected model, fold by fold.
4. Refit it on all train signals and evaluate it once on the test set, with a threshold of 0.5.
5. Inspect the model (see the table above).
6. Plot the confusion matrix, the ROC curve and the precision-recall curve.
7. Save the fitted model and its parts to the family's artifacts folder (`artifacts_LR/`, `artifacts_RF/`, `artifacts_xg/`, `artifacts_svm/`).

The saved artifacts are `model.pkl` (the whole pipeline, which takes the 10 raw feature columns as a numpy array), `estimator.pkl`, `scaler.pkl`, `pca.pkl`, `features_list.pkl`, `threshold.pkl`, `x_test.pkl`, `y_test.pkl`, `y_train.pkl` and `summary.json`. Load them with `joblib.load`.

Notes:

- **Scaling.** Logistic regression and SVM are standardized in both spaces. Random forest and XGBoost are not scaled.
- **PCA inside cross-validation.** The PCA notebooks chain StandardScaler → PCA → model, so every fold fits its own scaler and PCA.
- **All components are kept.** With all 10 components, PCA is a pure rotation. Logistic regression and SVM therefore give identical results in the raw and PCA spaces; only the tree models change.

`2_ml_model/5_model_comparison.ipynb` collects all models in one table: the cross-validation accuracy, precision and ROC-AUC as mean ± standard deviation over the 5 folds, and the same metrics on the test set. `2_ml_model/6_model_uncertainty.ipynb` adds 95% intervals to the test metrics (see [Uncertainty analysis](#uncertainty-analysis)).

## Tolerance window

### The idea, step by step

1. The logistic regression on the standardized features zⱼ = (featureⱼ − meanⱼ) / sdⱼ computes a score *s* = b₀ + Σ wⱼ · zⱼ and a probability p = 1 / (1 + e^(−s)).
2. p ≥ 0.5 is the same as *s* ≥ 0. So the boundary between pass and fail is a flat plane (a hyperplane), and a signal passes when it lies on the positive side.
3. Each zⱼ is linear in its feature, so the same rule can be written in the original units: **c₀ + Σ cⱼ · featureⱼ ≥ 0 → pass**, with cⱼ = wⱼ / sdⱼ and the means moved into c₀. This hyperplane, limited to the train min–max range of every feature, is the main tolerance window. Inside that range it decides exactly like the model and keeps the interactions between the features. A signal with any feature outside the train range fails, because the model was never fitted there.
4. Engineers often prefer an independent minimum and maximum per feature. A box cannot match a tilted plane exactly, so three per-feature windows approximate it.

### The three per-feature windows

All three are built inside a closed region: the pass side of the hyperplane and the train min–max range of every feature.

| Window                   | File                          | How it is built                                                                                                                | Trade-off                                                |
| ------------------------ | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| Empirical                | `1_empirical_window.csv`    | the min–max of the train signals inside the region, i.e. the signals the model passes, good or defective                      | built from real signals, but limited to the data at hand |
| Big (outer box)          | `2_big_window.csv`          | the smallest and largest value each feature can take inside the region: two linear programs per feature                        | widest; some of its corners lie outside the region       |
| Conservative (inner box) | `3_conservative_window.csv` | the box that lies fully inside the region, with the largest possible smallest width in standard deviations: one linear program | every point inside passes, but the box can be very small |

For the big and conservative windows, `p1_exists` is fixed at 1, because a valid M-shape needs its first peak and the feature is binary.

The conservative box must lie entirely inside the region. This is written as linear constraints with the worst-corner rule: for a constraint g · z ≤ h, take the upper limit of a feature where its coefficient is positive and the lower limit where it is negative. If that corner satisfies the constraint, the whole box does.

### Notebooks (`3_tolerance_window/1_original_features/`)

The window comes from the logistic regression on the standardized original features (`artifacts_LR/1_raw`). PCA with all 10 components is only a rotation, so the logistic regression in principal-component space gives exactly the same hyperplane.

| Notebook | What it does | Writes |
|---|---|---|
| `1_decision_region` | Writes the hyperplane in the original feature units, together with the train min–max of every feature | `0_data/7_tolerance_window/1_original_features/1_decision_region.csv` (columns `term`, `coefficient`, `min`, `max`) |
| `2_window_approximations` | Computes the empirical, big and conservative windows | `window_approximations/1_empirical_window.csv`, `2_big_window.csv`, `3_conservative_window.csv` |
| `3_window_comparison` | Uses every window as a classifier on the train and test signals: inside, TP, FP, FN, TN, accuracy, precision and recall | `4_attachments/13_tolerance_window/1_original_features/` (one table per window) |
| `4_window_uncertainty` | Bootstrap intervals for the windows' test scores and for the coefficients of the hyperplane (see [Uncertainty analysis](#uncertainty-analysis)) | `4_attachments/13_tolerance_window/1_original_features/` (four tables) |

### Using the tolerance window

`1_decision_region.csv` has one row per term: the `bias`, then one row per feature with its `coefficient` and its train `min` and `max`. A signal passes when the bias plus the sum of coefficient × feature value is at least 0 and every feature lies within its train min–max range. Example for the test signals:

```python
import pandas as pd

region = pd.read_csv("0_data/7_tolerance_window/1_original_features/1_decision_region.csv", index_col="term")
signals = pd.read_csv("0_data/6_PCA_dataset/1_features/3_features_test.csv")
features = region.index.drop("bias")

score = region.loc["bias", "coefficient"] + (signals[features] * region.loc[features, "coefficient"]).sum(axis=1)
in_range = signals[features].ge(region.loc[features, "min"]).all(axis=1) & signals[features].le(region.loc[features, "max"]).all(axis=1)
signals["pass"] = ((score >= 0) & in_range).astype(int)
```

The per-feature windows in `window_approximations/` have the columns `feature`, `min` and `max`. A signal passes a window when every feature lies within its limits.

The window was derived from the range of the train signals, so a signal outside that range fails it. 12 of the 492 test signals lie outside the train range.

## Uncertainty analysis

Every test score is measured on one particular set of cars, and the window is fitted on another. The uncertainty analysis shows how much the scores, and the window itself, would change with other cars.

It uses a bootstrap over **vehicles**, not signals. The signals of one car look alike, so resampling single signals would make the results look more certain than they are.

1. **How reliable are the test scores?** The 17 test vehicles are drawn with replacement 2000 times (seed 42). Each draw picks 17 vehicles, so some appear twice and others not at all, and every signal counts as often as its vehicle was drawn. The models and windows stay fixed and are scored on each draw. The 2.5th and 97.5th percentiles of the 2000 values form the 95% interval.
2. **Are the differences real?** Two models, or two windows, are scored on the same draws, and their difference is taken in each draw. If the 95% interval of the difference contains 0, the gap could be due to chance. The tables also give a two-sided bootstrap p-value (`p`) for each comparison, which is tested on its own at the 5% level.
3. **How stable is the window?** The 77 train vehicles are drawn with replacement 2000 times, and the scaler and the logistic regression (C = 0.01) are refitted on each draw. Each refit gives a new hyperplane in feature units, so every coefficient gets a 95% interval. Every test signal also gets a pass share: the share of the 2000 refitted windows that pass it, with the train range kept fixed.

| Notebook                                           | Writes to                                                                                                                                                                                                                    |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `2_ml_model/6_model_uncertainty`                 | `4_attachments/12_ml_model/6_model_uncertainty/`: `test_intervals.csv` (accuracy, precision, recall and ROC-AUC of every model) and `paired_differences.csv` (each model against the logistic regression on the original features) |
| `3_tolerance_window/1_original_features/4_window_uncertainty` | `4_attachments/13_tolerance_window/1_original_features/`: `window_intervals.csv`, `window_paired_differences.csv` (the empirical and big windows against the hyperplane), `coefficient_intervals.csv` and `test_pass_share.csv` |

In the comparison tables, `difference` is the compared model or window minus the reference, so a positive value favours the compared one.

The windows only say pass or fail, so they get no ROC-AUC. The conservative window holds no test signal, so its precision is undefined and has no interval.

## Project structure

```text
.
├── run_pipeline.py              runs every pipeline notebook in order
├── requirements.txt             Python packages with pinned versions
├── 0_data/                      all pipeline data (inputs and generated CSV files)
├── 1_preprocessing/             notebooks 0–12: from the JSON files to the PCA dataset
├── 2_ml_model/                  one folder per model family, plus 5_model_comparison.ipynb and 6_model_uncertainty.ipynb
├── 3_tolerance_window/          1_original_features/, four notebooks
├── 4_attachments/               figures and summary tables
├── 5_other_scripts/             explorations outside the run order
└── sensors-data/                Python virtual environment (created locally, see Getting started)
```

### `0_data/`

```text
0_data/
├── 0_raw_dataset/
│   ├── 0_json_data/                 input: one JSON file per test
│   ├── 1_ingested_dataset/          1_signal_values.csv, 2_signal_statistics.csv
│   └── 2_filtered_dataset/          0_filtered_signal_labels.csv (input: keep list with labels),
│                                    1_signal_values_filtered.csv, 2_signal_statistics_filtered.csv,
│                                    3_vehicle_labels.csv, 4_split.csv, 5_cv_folds.csv
├── 1_segmented_data/                1_segmentation_logs.csv, 2_manual_cuts.csv (input: hand cuts),
│                                    3_segmented_signals.csv
├── 2_normalized_data/               1_normalized_signals.csv, 2_normalized_train.csv, 3_normalized_test.csv
├── 3_peak_features/                 peak features: all, train, test
├── 4_dtw_features/                  DTW features: all, train, test; 2_barycenters/ (good and defective)
├── 5_FFT_features/                  FFT features: all, train, test; spectra of both barycenters
├── 6_PCA_dataset/
│   ├── 1_features/                  the 10 features, unscaled: all, train, test
│   └── 2_pca/                       their principal-component scores: all, train, test
└── 7_tolerance_window/
    └── 1_original_features/         1_decision_region.csv, window_approximations/
```

Files are numbered in the order they are written within their folder. User inputs carry the prefix `0_`; the hand-cut list `2_manual_cuts.csv` is also an input. From the split on, every table carries the columns `vehicle` and `label`, and the files with all signals also carry `split`.

### Pipeline notebooks (`1_preprocessing/`)

| Notebook                     | What it does                                                                                                                                                                    |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0_data_ingestion`         | Flattens every JSON test into one row per sample, with statistics per signal, and plots the signal lengths and an example test                                                  |
| `1_filter_signals`         | Keeps the tests in the keep list and reports the removed tests, the duplicate tests and the label balance per wheel                                                             |
| `2_automated_segmentation` | Finds p1 and p2 and cuts every signal automatically. Writes the segmentation log.                                                                                               |
| `3_manual_segmentation`    | Applies the hand cuts on top of the automatic ones, marks them `source = manual` in the log, and writes the segmented signals. Its last cells edit the hand cuts (see below). |
| `4_validate_segmentation`  | Checks the segmentation for consistency, then reports outcomes, boundary methods, segment lengths and hand-cut rates                                                            |
| `5_plot_segmented_signals` | Writes a PDF with every segmented signal for visual review                                                                                                                      |
| `6_vehicle_analysis`       | Maps every test name to a vehicle                                                                                                                                               |
| `7_train_test_split`       | Splits by vehicle (`StratifiedGroupKFold`, seed 42, the fold closest to 80/20) and builds the 5 cross-validation folds of the train signals the same way                      |
| `8_normalization`          | Resamples every segment to 100 points over its duration and scales it to an area of 1                                                                                           |
| `9_peak_features`          | `p1_exists` and `p1_ratio`                                                                                                                                                  |
| `10_dtw_features`          | Computes both barycenters from the train signals, then the DTW cost and path length of every signal against each. Plots each barycenter over its train signals and a DTW example (cost matrix and alignment) |
| `11_fft_features`          | The four spectral errors of the cool-down against both barycenters                                                                                                              |
| `12_pca_dataset`           | Joins the 10 features, plots their correlation map, fits the scaler and the PCA on the train signals, plots the explained variance, and writes the features and the principal-component scores |

### `4_attachments/`

Figures (600 DPI) and summary tables, one folder per notebook that produces them, numbered in the order the pipeline generates them:

```text
1_data_ingestion    2_filter_signals    3_validate_segmentation    4_plot_segmented_signals
5_vehicle_analysis  6_train_test_split  7_normalization            8_peak_features
9_dtw_features      10_fft_features     11_pca_dataset             12_ml_model    13_tolerance_window
```

The main results are in:

- `12_ml_model/<family>/<notebook>/`: the grid search results, cross-validation and test metrics, model inspection, confusion matrix, ROC and precision-recall curves of every model
- `12_ml_model/5_model_comparison/model_comparison.csv`: all models side by side
- `12_ml_model/6_model_uncertainty/`: 95% intervals of the test metrics and the paired comparisons of the models
- `11_pca_dataset/`: the fitted scaler and PCA (`scaler.joblib`, `pca.joblib`), the loadings and the explained variance
- `13_tolerance_window/1_original_features/`: the scores of the hyperplane window and its three approximations, their 95% intervals and comparisons, the coefficient intervals and the pass share of every test signal

The attachments hold no copies of pipeline data; those live only in `0_data/`.

### `5_other_scripts/`

`1_barycenter_features.ipynb` runs the two DTW barycenters through the feature functions as if they were measured signals, and computes their principal-component scores and their probability under the logistic regression. It writes no files and is not part of `run_pipeline.py`.

## Getting started

### 1. Set up the environment

The project uses Python 3.14 and the packages pinned in `requirements.txt`: numpy, pandas, scipy, scikit-learn, joblib, xgboost, dtaidistance and matplotlib, plus Jupyter and nbconvert to run the notebooks.

From the project root, create a virtual environment named `sensors-data` and install the packages:

```bash
py -3.14 -m venv sensors-data
```

```bash
sensors-data/Scripts/python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `python3.14 -m venv sensors-data` and `sensors-data/bin/python` instead.

### 2. Run the whole pipeline

From the project root:

```bash
sensors-data/Scripts/python.exe run_pipeline.py
```

The script:

- runs all 27 notebooks in order: preprocessing, models, model comparison and model uncertainty, then the tolerance window
- runs each notebook from its own folder and saves its outputs inside it
- prints `OK` and the run time for each notebook
- stops at the first failure and shows the end of the error

The notebooks in `5_other_scripts/` are not run.

### 3. Run a single notebook

Open it in Jupyter or VS Code with the `sensors-data` environment, or run it from its own folder, e.g.:

```bash
cd 1_preprocessing
```

```bash
../sensors-data/Scripts/jupyter-nbconvert.exe --to notebook --execute --inplace 8_normalization.ipynb
```

Notebooks always have to run from their own folder, because all paths are relative to it. After changing a notebook, also run the notebooks after it that read its outputs, or simply the whole pipeline.

### 4. Change a hand cut

The hand cuts are listed in `0_data/1_segmented_data/2_manual_cuts.csv` with the columns `test_id, position, side, start, end`. `start` and `end` are raw sample indices, and `end` is exclusive. To edit them, use the last three cells of `1_preprocessing/3_manual_segmentation.ipynb`:

1. Set `EDIT_SIGNAL`, e.g. `(863, "front", "right")`.
2. Set `MODE`:
   - `custom` uses `START` and `END`
   - `full` keeps the whole signal
   - `auto` removes the hand cut
3. Run the preview cell and check the plot.
4. Set `CONFIRM = True` and run the last cell.

`custom` and `full` update the hand-cut list, the segmentation log and the segmented signals at once. `auto` only removes the cut from the list; run `2_automated_segmentation` and then `3_manual_segmentation` to bring the automatic cut back.

The edit cells overwrite `2_manual_cuts.csv`, so keep a backup copy of it. After any change, run every notebook from `4_validate_segmentation` on, or simply the whole pipeline.

## Conventions

- **Run order.** Notebooks are numbered in the order they run. Data files are numbered within their folder in the order they are written.
- **Relative paths.** No notebook uses absolute paths, so the folder can be copied or moved anywhere.
- **Built-in checks.** Every notebook validates its outputs. It prints `[OK ]` or `[FAIL]` for each check and stops if any check fails.
- **Train only.** The barycenters, the scaler, the PCA, the grid levels and the window limits are all computed from the train signals. The test set is used only for the final evaluation.
- **Reproducible.** Every random step uses the seed 42. Running the pipeline from the raw inputs reproduces every output, apart from the timing columns of the grid searches and the creation date of the PDF.
- **Exact floats.** Read the CSV files with `pd.read_csv(..., float_precision="round_trip")` to get the values exactly as written.
- **Wheel colors** in all figures: front left `#2a78d6`, front right `#eb6834`, rear left `#1baf7a`, rear right `#eda100`.

## Notes and limitations

- **Labels.** The labels come from visual inspection by the author and a domain expert. Borderline cases were labeled defective. The models, and therefore the windows, reproduce this judgment, including its errors.
- **Linear boundary.** The window comes from a logistic regression, so the boundary is a plane. A curved acceptance region would only be approximated.
- **Per-feature windows are approximations.** Only the hyperplane window decides exactly like the model (inside the train range). The per-feature windows trade realism (empirical), coverage (big) and guaranteed feasibility (conservative).
- **Uncertainty intervals.** The features stay fixed during the bootstrap: the DTW barycenters are not recomputed for each draw, so the intervals somewhat understate the uncertainty. With only 17 test vehicles, the test intervals are wide.
- **Measurement chain.** The test bench and its hardware are outside the scope of this project, and no measurement system analysis (gauge R&R) has been performed.
