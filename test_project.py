# FINAL PROJECT QUALITY TEST

from pathlib import Path

import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent

print("=" * 60)
print("FINAL PROJECT QUALITY CHECK")
print("=" * 60)

# TEST 1 - REQUIRED FILES

required_files = [
    ".streamlit/config.toml",
    "dashboard/app.py",
    "dashboard/utils.py",
    "dashboard/styles.css",
    "data/cleaned_lumpy.csv",
    "models/optimized_random_forest.joblib",
    "reports/model_performance_percentage.csv",
    "reports/geographic_model_performance.csv",
    "reports/advanced_evaluation_summary.csv",
    "reports/geographic_cross_validation.csv",
    "reports/random_forest_feature_importance.csv",
    "reports/best_random_forest_parameters.csv",
    "reports/hyperparameter_tuning_results.csv"
]

for filename in required_files:

    path = ROOT / filename

    assert path.is_file(), f"Missing: {filename}"

    assert path.stat().st_size > 0, (
        f"Empty file: {filename}"
    )

    print(f"PASS | {filename}")


# TEST 2 - DATASET VALIDATION

df = pd.read_csv(
    ROOT / "data/cleaned_lumpy.csv"
)

assert df.shape == (23726, 17)

assert df.isnull().sum().sum() == 0

assert df.duplicated().sum() == 0

assert set(df["lumpy"].unique()) == {0, 1}

print("\nPASS | Dataset validation")
print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", df.duplicated().sum())


# TEST 3 - CHART VALIDATION

charts = list(
    (ROOT / "charts").glob("*.png")
)

assert len(charts) >= 24

for chart in charts:

    assert chart.stat().st_size > 0

print("\nPASS | Chart validation")
print("Total charts:", len(charts))


# TEST 4 - MODEL LOADING

model = joblib.load(
    ROOT / "models/optimized_random_forest.joblib"
)

print("\nPASS | Optimized model loaded")


# TEST 5 - SINGLE PREDICTION

X = df.drop(columns=["lumpy"])

sample = X.head(1)

prediction = model.predict(sample)

probability = model.predict_proba(sample)

assert len(prediction) == 1

assert prediction[0] in [0, 1]

assert np.isfinite(probability).all()

assert np.allclose(
    probability.sum(axis=1), 1
)

print("\nPASS | Single prediction")
print("Predicted class:", prediction[0])
print(
    "Positive class score:",
    round(probability[0][1] * 100, 2),
    "%"
)


# TEST 6 - BATCH PREDICTION

batch = X.head(100)

batch_predictions = model.predict(batch)

batch_probabilities = model.predict_proba(batch)

assert len(batch_predictions) == 100

assert batch_probabilities.shape == (100, 2)

assert np.isfinite(batch_probabilities).all()

assert np.allclose(
    batch_probabilities.sum(axis=1), 1
)

print("\nPASS | Batch prediction")
print("Total predictions:", len(batch_predictions))
print(
    "Predicted positive:",
    int((batch_predictions == 1).sum())
)
print(
    "Predicted negative:",
    int((batch_predictions == 0).sum())
)


# TEST 7 - PERFORMANCE REPORT

results = pd.read_csv(
    ROOT / "reports/geographic_model_performance.csv"
)

best = results.loc[
    results["Model"] == "Tuned Random Forest"
].iloc[0]

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC",
    "Average Precision"
]

print("\nOPTIMIZED MODEL PERFORMANCE")

for metric in metrics:

    assert 0 <= best[metric] <= 100

    print(f"{metric}: {best[metric]:.2f}%")


# FINAL RESULT

print("\n" + "=" * 60)
print("ALL AUTOMATED QUALITY CHECKS PASSED!")
print("PROJECT READY FOR FINAL DEPLOYMENT CHECKS")
print("=" * 60)