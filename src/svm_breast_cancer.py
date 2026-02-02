import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    ConfusionMatrixDisplay
)

# ---------------------------
# Setup folders
# ---------------------------
os.makedirs("../outputs", exist_ok=True)
os.makedirs("../models", exist_ok=True)

# ---------------------------
# Load dataset
# ---------------------------
data = load_breast_cancer()
X, y = data.data, data.target

# ---------------------------
# Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# Pipeline (Scaler + SVM)
# ---------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(probability=True))
])

# ---------------------------
# Hyperparameter tuning
# ---------------------------
param_grid = {
    "svm__kernel": ["linear", "rbf"],
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.01, 0.1]
}

grid = GridSearchCV(
    pipe,
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# ---------------------------
# Evaluation
# ---------------------------
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("Best Parameters:", grid.best_params_)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------------------
# Confusion Matrix
# ---------------------------
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm)
disp.plot(cmap="Blues")
plt.title("SVM Confusion Matrix")
plt.savefig("../outputs/confusion_matrix.png", dpi=120)
plt.close()

# ---------------------------
# ROC Curve
# ---------------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve – SVM")
plt.legend()
plt.savefig("../outputs/roc_curve.png", dpi=120)
plt.close()

# ---------------------------
# Save model
# ---------------------------
joblib.dump(best_model, "../models/svm_best_model.joblib")

print("✅ Outputs saved | Model stored | Task-11 completed")
