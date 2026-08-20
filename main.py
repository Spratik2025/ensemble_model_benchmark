import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold

try:
    from xgboost import XGBClassifier
except ImportError:
    raise ImportError(
        "XGBoost is not installed. Run: pip install xgboost"
    )

RANDOM_STATE = 42
TEST_SIZE = 0.20
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------
# 1. LOAD DATASET
# ---------------------------------------------------------
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target
feature_names = X.columns

print("=" * 70)
print("ENSEMBLE MODEL BENCHMARK")
print("=" * 70)
print(f"Dataset shape: {X.shape}")
print("Target: malignant (0) / benign (1)")

# ---------------------------------------------------------
# 2. IDENTICAL TRAIN / TEST SPLIT FOR ALL MODELS
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

# ---------------------------------------------------------
# 3. DEFINE MODELS + HYPERPARAMETER GRIDS
# ---------------------------------------------------------
models = {
    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5]
        }
    },

    "Gradient Boosting": {
        "model": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.10],
            "max_depth": [2, 3]
        }
    },

    "XGBoost": {
        "model": XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1
        ),
        "params": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.10],
            "max_depth": [3, 5]
        }
    }
}

results = []
importance_table = pd.DataFrame(index=feature_names)
best_models = {}

# ---------------------------------------------------------
# 4. GRID SEARCH + TRAINING + TEST EVALUATION
# ---------------------------------------------------------
for name, config in models.items():
    print("\n" + "-" * 70)
    print(f"Training: {name}")

    search = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True
    )

    start_time = time.perf_counter()
    search.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    best_model = search.best_estimator_
    best_models[name] = best_model

    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "F1 Score": f1,
        "CV Best F1": search.best_score_,
        "Training Time (seconds)": training_time,
        "Best Parameters": str(search.best_params_)
    })

    # Feature importance
    importance_table[name] = best_model.feature_importances_

    print(f"Best parameters: {search.best_params_}")
    print(f"CV best F1    : {search.best_score_:.4f}")
    print(f"Test accuracy : {accuracy:.4f}")
    print(f"Test F1       : {f1:.4f}")
    print(f"Training time : {training_time:.4f} seconds")

    # Save classification report
    report = classification_report(y_test, y_pred)
    with open(
        OUTPUT_DIR / f"{name.lower().replace(' ', '_')}_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(f"{name}\n")
        file.write("=" * 60 + "\n")
        file.write(f"Best parameters: {search.best_params_}\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(confusion_matrix(y_test, y_pred)))

# ---------------------------------------------------------
# 5. RESULTS TABLE
# ---------------------------------------------------------
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)
print(
    results_df[
        ["Model", "Accuracy", "F1 Score", "CV Best F1", "Training Time (seconds)"]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 6. FEATURE IMPORTANCE COMPARISON
# ---------------------------------------------------------
importance_table.to_csv(
    OUTPUT_DIR / "feature_importances.csv"
)

# Top 15 features by average importance
importance_table["Average"] = importance_table.mean(axis=1)
top_features = importance_table.sort_values(
    "Average", ascending=False
).head(15)

# Plot feature importances
ax = top_features[["Random Forest", "Gradient Boosting", "XGBoost"]].plot(
    kind="bar",
    figsize=(14, 7)
)
ax.set_title("Top 15 Feature Importances Across Ensemble Models")
ax.set_xlabel("Features")
ax.set_ylabel("Importance")
plt.xticks(rotation=75)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "feature_importance_comparison.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 7. PERFORMANCE COMPARISON PLOT
# ---------------------------------------------------------
performance_plot = results_df.set_index("Model")[
    ["Accuracy", "F1 Score"]
]

ax = performance_plot.plot(
    kind="bar",
    figsize=(10, 6)
)
ax.set_title("Performance Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0.8, 1.01)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "performance_comparison.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 8. TRAINING TIME PLOT
# ---------------------------------------------------------
time_plot = results_df.set_index("Model")[
    "Training Time (seconds)"
]

ax = time_plot.plot(
    kind="bar",
    figsize=(10, 6)
)
ax.set_title("Training Time Comparison")
ax.set_ylabel("Seconds")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_time_comparison.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 9. TOP FEATURES AGREEMENT
# ---------------------------------------------------------
top_feature_sets = {}

for model_name in ["Random Forest", "Gradient Boosting", "XGBoost"]:
    top_feature_sets[model_name] = set(
        importance_table[model_name]
        .sort_values(ascending=False)
        .head(10)
        .index
    )

common_features = (
    top_feature_sets["Random Forest"]
    & top_feature_sets["Gradient Boosting"]
    & top_feature_sets["XGBoost"]
)

print("\nTop 10 features common to all 3 models:")
for feature in sorted(common_features):
    print("-", feature)

# ---------------------------------------------------------
# 10. AUTOMATIC CONCLUSION
# ---------------------------------------------------------
best_model_row = results_df.loc[
    results_df["F1 Score"].idxmax()
]

fastest_model_row = results_df.loc[
    results_df["Training Time (seconds)"].idxmin()
]

conclusion = f"""
ENSEMBLE MODEL BENCHMARK CONCLUSION
====================================

Best model by test F1 score:
{best_model_row['Model']} with F1 = {best_model_row['F1 Score']:.4f}

Fastest model:
{fastest_model_row['Model']} with training time =
{fastest_model_row['Training Time (seconds)']:.4f} seconds.

Interpretation:
Random Forest uses bagging, where many decision trees are trained on
different bootstrap samples and their predictions are aggregated. This
mainly reduces variance and generally provides a strong baseline.

Gradient Boosting builds trees sequentially, with each new tree attempting
to correct errors made by previous trees. This sequential error-correction
can reduce bias and produce strong predictive performance.

XGBoost is an optimized gradient boosting implementation that adds
regularization and efficient tree-building techniques. Its performance
depends strongly on parameters such as learning_rate, n_estimators and
max_depth.

On this dataset, the model with the highest F1 score is considered the
winner because F1 balances precision and recall. Training time should also
be considered when selecting a model for practical deployment.

The three models may not rank features identically because they learn the
data using different ensemble strategies. The common top features provide
evidence of which variables are consistently useful.
"""

with open(
    OUTPUT_DIR / "conclusion.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(conclusion.strip())

print(conclusion)

print("\nAll output files have been saved in the 'outputs' folder.")
