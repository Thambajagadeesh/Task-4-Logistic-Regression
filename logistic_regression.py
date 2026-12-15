import pandas as pd

print("\n========== DATASET EXPLORATION ==========")

df = pd.read_csv("dataset/breast_cancer.csv")

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nDiagnosis Distribution:")
print(df["diagnosis"].value_counts())

print("\nDataset Exploration Completed Successfully!")

print("\n========== DATA PREPROCESSING ==========")

print("Shape Before Cleaning:", df.shape)

df = df.drop(
    columns=["id", "Unnamed: 32"],
    errors="ignore"
)

df = df.drop_duplicates()

df["diagnosis"] = df["diagnosis"].map({
    "B": 0,
    "M": 1
})

df = df.dropna()

print("\nShape After Cleaning:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nEncoded Diagnosis Distribution:")
print(df["diagnosis"].value_counts())

print("\nCleaned Dataset:")
print(df.head())

print("\nData Preprocessing Completed Successfully!")
print("\n========== FEATURE AND TARGET SELECTION ==========")

X = df.drop(columns=["diagnosis"])

y = df["diagnosis"]

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nFeature Names:")
print(X.columns.tolist())

print("\nFeature Shape:", X.shape)

print("Target Shape:", y.shape)

print("Number of Features:", X.shape[1])

print("\nTarget Class Distribution:")
print(y.value_counts())

print("\nFeature and Target Selection Completed Successfully!")

from sklearn.model_selection import train_test_split

print("\n========== TRAIN-TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Feature Shape:", X_train.shape)
print("Testing Feature Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())

print("\nTrain-Test Split Completed Successfully!")

from sklearn.preprocessing import StandardScaler

print("\n========== FEATURE STANDARDIZATION ==========")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nBefore Standardization:")
print(X_train.head())

print("\nAfter Standardization:")
print(X_train_scaled[:5])

print("\nStandardized Training Shape:")
print(X_train_scaled.shape)

print("\nStandardized Testing Shape:")
print(X_test_scaled.shape)

print("\nFeature Standardization Completed Successfully!")

from sklearn.linear_model import LogisticRegression

print("\n========== LOGISTIC REGRESSION TRAINING ==========")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\nModel Intercept:")
print(model.intercept_)

print("\nModel Coefficients:")
print(model.coef_)

prediction_results = pd.DataFrame({
    "Actual Diagnosis": y_test.values,
    "Predicted Diagnosis": y_pred,
    "Malignant Probability": y_prob
})

print("\nActual vs Predicted Results:")
print(prediction_results.head(10))

print("\nTotal Predictions:", len(y_pred))

print("\nLogistic Regression Training Completed Successfully!")

import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

print("\n========== CONFUSION MATRIX ==========")

os.makedirs("visualizations", exist_ok=True)
os.makedirs("results", exist_ok=True)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()

plt.savefig(
    "visualizations/confusion_matrix.png",
    dpi=300
)

plt.close()

prediction_results.to_csv(
    "results/prediction_results.csv",
    index=False
)

print("\nConfusion Matrix Saved Successfully!")

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Benign", "Malignant"]
))

metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "Score": [accuracy, precision, recall, f1]
})

metrics.to_csv(
    "results/evaluation_metrics.csv",
    index=False
)

plt.figure(figsize=(8, 5))

bars = plt.bar(
    metrics["Metric"],
    metrics["Score"],
    color=["steelblue", "seagreen", "orange", "purple"]
)

plt.bar_label(bars, fmt="%.4f", padding=3)

plt.title("Logistic Regression - Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.tight_layout()

plt.savefig(
    "visualizations/evaluation_metrics.png",
    dpi=300
)

plt.close()

print("\nModel Evaluation Completed Successfully!")

from sklearn.metrics import roc_curve, roc_auc_score

print("\n========== ROC CURVE AND AUC ==========")

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc_score = roc_auc_score(y_test, y_prob)

print(f"\nROC-AUC Score: {auc_score:.4f}")

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    color="darkorange",
    linewidth=2,
    label=f"Logistic Regression (AUC = {auc_score:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    color="navy",
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Logistic Regression - ROC Curve")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/roc_curve.png",
    dpi=300
)

plt.close()

roc_results = pd.DataFrame({
    "False Positive Rate": fpr,
    "True Positive Rate": tpr,
    "Threshold": thresholds
})

roc_results.to_csv(
    "results/roc_curve_results.csv",
    index=False
)

pd.DataFrame({
    "Metric": ["ROC-AUC"],
    "Score": [auc_score]
}).to_csv(
    "results/auc_score.csv",
    index=False
)

print("\nROC Curve and AUC Analysis Completed Successfully!")

import numpy as np

print("\n========== SIGMOID FUNCTION ==========")

z = np.linspace(-10, 10, 200)

sigmoid = 1 / (1 + np.exp(-z))

plt.figure(figsize=(8, 6))

plt.plot(
    z,
    sigmoid,
    color="royalblue",
    linewidth=2,
    label="Sigmoid Function"
)

plt.axhline(
    y=0.5,
    color="red",
    linestyle="--",
    label="Classification Threshold = 0.5"
)

plt.axvline(
    x=0,
    color="gray",
    linestyle="--"
)

plt.xlabel("Input Score (z)")
plt.ylabel("Predicted Probability")
plt.title("Logistic Regression - Sigmoid Function")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/sigmoid_function.png",
    dpi=300
)

plt.close()

print("\nSigmoid Function Visualization Saved Successfully!")

from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (
    cross_val_predict,
    StratifiedKFold
)

print("\n========== THRESHOLD TUNING ==========")

pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        random_state=42
    )
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

validation_prob = cross_val_predict(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba"
)[:, 1]

threshold_values = np.arange(0.1, 0.91, 0.05)

threshold_results = []

for threshold in threshold_values:

    predictions = (
        validation_prob >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": round(threshold, 2),
        "Accuracy": accuracy_score(y_train, predictions),
        "Precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "Recall": recall_score(y_train, predictions),
        "F1-Score": f1_score(y_train, predictions)
    })

threshold_df = pd.DataFrame(threshold_results)

best_row = threshold_df.loc[
    threshold_df["F1-Score"].idxmax()
]

best_threshold = best_row["Threshold"]

print("\nTraining Cross-Validation Results:")
print(threshold_df.to_string(index=False))

print(f"\nBest Threshold: {best_threshold:.2f}")

tuned_predictions = (
    y_prob >= best_threshold
).astype(int)

print("\nTuned Test Accuracy:",
      accuracy_score(y_test, tuned_predictions))

print("Tuned Test Precision:",
      precision_score(y_test, tuned_predictions, zero_division=0))

print("Tuned Test Recall:",
      recall_score(y_test, tuned_predictions))

print("Tuned Test F1-Score:",
      f1_score(y_test, tuned_predictions))

print("\nTuned Confusion Matrix:")
print(confusion_matrix(y_test, tuned_predictions, labels=[0, 1]))

threshold_df.to_csv(
    "results/threshold_tuning.csv",
    index=False
)

comparison = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "Default Threshold": [
        accuracy, precision, recall, f1
    ],
    "Tuned Threshold": [
        accuracy_score(y_test, tuned_predictions),
        precision_score(y_test, tuned_predictions, zero_division=0),
        recall_score(y_test, tuned_predictions),
        f1_score(y_test, tuned_predictions)
    ]
})

comparison.to_csv(
    "results/threshold_comparison.csv",
    index=False
)

plt.figure(figsize=(9, 6))

for metric in ["Accuracy", "Precision", "Recall", "F1-Score"]:

    plt.plot(
        threshold_df["Threshold"],
        threshold_df[metric],
        marker="o",
        label=metric
    )

plt.axvline(
    x=best_threshold,
    color="red",
    linestyle="--",
    label=f"Best Threshold = {best_threshold:.2f}"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Logistic Regression - Threshold Tuning")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/threshold_tuning.png",
    dpi=300
)

plt.close()

print("\nThreshold Tuning Completed Successfully!")