🎯 Project Overview

This project implements a Supervised Machine Learning pipeline using Support Vector Machine (SVM) to classify breast tumors as Malignant (1) or Benign (0). The study emphasizes:

The importance of feature scaling for SVM,

Comparison between Linear and RBF kernels,

Robust model selection via GridSearchCV, and

Model evaluation using clinically relevant performance metrics.

The model is trained on the built-in Breast Cancer dataset from Scikit-learn, ensuring full reproducibility and compliance with internship guidelines.

📁 Project Structure
Task-11-SVM-Breast-Cancer/
│
├── src/
│   └── svm_breast_cancer.py
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│
├── models/
│   └── svm_best_model.joblib
│
├── README.md
└── .gitignore

📊 Dataset Information

Source: sklearn.datasets.load_breast_cancer

Total Samples: 569

Features: 30 numerical features (mean, SE, and worst statistics of cell nuclei)

Target Variable:

0 → Benign

1 → Malignant

🛠 Technologies Used

Python 3.11

Libraries:

pandas

numpy

scikit-learn

matplotlib

joblib

🧠 Machine Learning Methodology
🔹 Step 1 — Data Preprocessing

Train-test split: 80% train / 20% test

Standardization using StandardScaler (critical for SVM performance)

🔹 Step 2 — Model Training

A Pipeline is used:

StandardScaler → SVM Classifier

🔹 Step 3 — Hyperparameter Tuning

GridSearchCV optimizes:

Kernel: linear, rbf

C: [0.1, 1, 10]

Gamma: ["scale", 0.01, 0.1]

Best model is selected based on ROC-AUC score.

📈 Model Evaluation Metrics

The following performance measures are reported:

Accuracy

Precision

Recall

F1-Score

ROC-AUC Score

Visual Outputs Generated:

✔ Confusion Matrix → outputs/confusion_matrix.png
✔ ROC Curve → outputs/roc_curve.png

💾 Model Persistence

The best-performing SVM model is saved as:

models/svm_best_model.joblib


This enables:

Reproducibility

Deployment readiness

Future inference without retraining

▶️ How to Run the Project
Step 1 — Install Dependencies
pip install numpy pandas matplotlib scikit-learn joblib

Step 2 — Run the Script
cd src
python svm_breast_cancer.py

Step 3 — Check Outputs

All outputs will be automatically saved in:

outputs/
models/

🧪 Key Learnings

SVM is highly effective for high-dimensional biomedical data.

Feature scaling significantly improves classifier performance.

RBF kernel generally outperforms Linear kernel for complex decision boundaries.

ROC-AUC is a more reliable metric than accuracy in medical classification.

📌 Conclusion

This project demonstrates a complete, production-ready SVM classification pipeline including:

Data preprocessing

Model selection

Evaluation

Visualization

Model storage