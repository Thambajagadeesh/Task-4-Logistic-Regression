# Breast Cancer Classification Using Logistic Regression

## Project Overview

This project was developed as part of Task 4 of the AI & ML Internship at Elevate Labs. The objective is to build a binary classification model using Logistic Regression to classify breast cancer records as benign or malignant based on numerical features.

## Objectives

- Perform data exploration and preprocessing.
- Apply feature standardization.
- Train a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Analyze the ROC curve and AUC score.
- Understand the sigmoid function.
- Perform classification threshold tuning using cross-validation.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code
- Git and GitHub

## Dataset

The project uses the Breast Cancer Wisconsin Diagnostic dataset, containing 569 records and 30 numerical input features.

Target classes:

- 0 — Benign
- 1 — Malignant

## Project Workflow

1. Dataset loading and exploration
2. Data cleaning and preprocessing
3. Feature and target selection
4. Stratified train-test split (80:20)
5. Feature standardization using StandardScaler
6. Logistic Regression model training
7. Confusion matrix analysis
8. Model performance evaluation
9. ROC-AUC analysis
10. Sigmoid function visualization
11. Threshold tuning using five-fold cross-validation

## Model Performance

The Logistic Regression model achieved the following results on the test dataset using the default classification threshold of 0.5.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 96.49% |
| Precision | 97.50% |
| Recall | 92.86% |
| F1-Score | 95.12% |

### Confusion Matrix

| Metric | Count |
|---|---:|
| True Negatives | 71 |
| False Positives | 1 |
| False Negatives | 3 |
| True Positives | 39 |

The model correctly classified 110 out of 114 test records.

## Visualizations

- Confusion Matrix
- Model Evaluation Metrics
- ROC Curve
- Sigmoid Function
- Classification Threshold Tuning

## Threshold Tuning

Five-fold stratified cross-validation is applied to the training dataset to identify a classification threshold that maximizes the F1-score. The selected threshold is evaluated on the test dataset and compared with the default threshold.

Detailed evaluation results are available in the results directory.

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/Thambajagadeesh/Task-4-Logistic-Regression.git
```

Navigate to the project directory:

```bash
cd Task-4-Logistic-Regression
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Execute the Python program:

```bash
python logistic_regression.py
```

## Conclusion

This project demonstrates the practical implementation of Logistic Regression for binary classification. It highlights the importance of data preprocessing, feature standardization, classification metrics and threshold selection in machine learning.

This project is intended for educational purposes and is not a clinically validated diagnostic system.

## Author

**Thamba Jagadeesh**

AI & ML Intern — Elevate Labs

GitHub: https://github.com/Thambajagadeesh