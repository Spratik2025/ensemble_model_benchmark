# Ensemble Model Benchmark

## Internship Task

This project compares three ensemble classification algorithms on the same
dataset and the same train/test split:

1. Random Forest
2. Gradient Boosting
3. XGBoost

The project tunes important hyperparameters, compares Accuracy and F1 Score,
compares feature importances, measures training time, and produces a written
conclusion.

## Dataset

The project uses the Breast Cancer Wisconsin Diagnostic dataset available
through `sklearn.datasets.load_breast_cancer`.

This is a binary classification dataset with 30 numeric input features.

## Project Flow

Dataset
   ↓
Data inspection
   ↓
Train/Test Split
   ↓
Same split given to all models
   ↓
Hyperparameter tuning using 5-fold Stratified CV
   ↓
Random Forest ─┐
Gradient Boosting ─┼─→ Predictions
XGBoost ───────────┘
   ↓
Accuracy + F1 Score
   ↓
Feature Importance Comparison
   ↓
Training Time Comparison
   ↓
Final Winner + Conclusion

## How to Run in PyCharm

### 1. Create the project

Create a new PyCharm project and copy all project files into it.

### 2. Create virtual environment

PyCharm can create a `.venv` automatically.

### 3. Install packages

Open PyCharm Terminal and run:

```bash
pip install -r requirements.txt
```

If XGBoost gives an installation issue, run:

```bash
pip install xgboost
```

### 4. Run

Open `main.py` and click the green Run button.

Or use:

```bash
python main.py
```

## Output Files

After execution, the `outputs` folder contains:

- `model_comparison.csv`
- `feature_importances.csv`
- `performance_comparison.png`
- `feature_importance_comparison.png`
- `training_time_comparison.png`
- individual classification reports
- `conclusion.txt`

## Important Internship Requirements Covered

- Same dataset
- Same train/test split
- Random Forest
- Gradient Boosting
- XGBoost
- Hyperparameter tuning
- Accuracy
- F1 Score
- Feature importance comparison
- Training time comparison
- Final conclusion

## Notes

The exact scores and training times can vary slightly depending on the
computer hardware, Python version, scikit-learn version and XGBoost version.
Therefore, use the values generated on your own PyCharm system in the final
internship report.
