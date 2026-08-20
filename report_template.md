# Internship Task Report: Ensemble Model Benchmark

## 1. Title

Comparison of Random Forest, Gradient Boosting and XGBoost on a Common
Classification Dataset

## 2. Objective

The objective of this task is to train and compare three ensemble learning
methods on the same dataset and identical train/test split. The models are
Random Forest, Gradient Boosting and XGBoost.

## 3. Dataset

Dataset: Breast Cancer Wisconsin Diagnostic Dataset

Source used in implementation:
`sklearn.datasets.load_breast_cancer`

Task type: Binary classification.

## 4. Methodology

The dataset is divided into 80% training data and 20% testing data using a
stratified split with a fixed random state.

The same training and testing data are supplied to all three algorithms.

Hyperparameter tuning is performed using GridSearchCV with 5-fold
Stratified Cross-Validation.

## 5. Models

### Random Forest

Random Forest is a bagging-based ensemble method. It trains multiple decision
trees on bootstrap samples and combines their predictions. This generally
reduces variance.

Important tuned parameters:

- n_estimators
- max_depth
- min_samples_split

### Gradient Boosting

Gradient Boosting builds decision trees sequentially. Each new tree attempts
to reduce the errors produced by the previous ensemble.

Important tuned parameters:

- n_estimators
- learning_rate
- max_depth

### XGBoost

XGBoost is an optimized gradient boosting algorithm designed for efficient
and regularized tree boosting.

Important tuned parameters:

- n_estimators
- learning_rate
- max_depth

## 6. Evaluation Metrics

### Accuracy

Accuracy is the proportion of correctly classified observations.

### F1 Score

F1 score is the harmonic mean of precision and recall. It is useful when both
false positives and false negatives matter.

## 7. Results

Run `main.py` and copy the values from:

`outputs/model_comparison.csv`

Recommended table:

| Model | Accuracy | F1 Score | Training Time |
|---|---:|---:|---:|
| Random Forest | Add result | Add result | Add result |
| Gradient Boosting | Add result | Add result | Add result |
| XGBoost | Add result | Add result | Add result |

## 8. Feature Importance

Use:

`outputs/feature_importance_comparison.png`

Discuss whether the three models agree on the top features.

## 9. Training Time

Use:

`outputs/training_time_comparison.png`

Explain which model trained fastest and which required the most time on your
computer.

## 10. Conclusion

The final conclusion should be based on the actual generated F1 scores and
training times.

The model with the highest F1 score can be considered the best-performing
model for this dataset. Random Forest reduces variance through bagging,
whereas Gradient Boosting and XGBoost use sequential error correction to
reduce predictive error.

## 11. Screenshots to Add

Add screenshots of:

1. PyCharm project structure
2. Successful package installation
3. Program execution
4. Model comparison table
5. Feature importance graph
6. Performance graph
7. Training time graph
8. Final conclusion/output
