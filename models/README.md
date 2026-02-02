# Trained Model Files

This folder contains the trained Support Vector Machine (SVM) model used for
Breast Cancer classification.

File:
- svm_best_model.joblib → Best-performing SVM model selected via GridSearchCV.

How to load the model:
```python
import joblib
model = joblib.load("models/svm_best_model.joblib")
This model was trained using:

Scikit-Learn SVM (Support Vector Classifier)

StandardScaler for feature scaling

GridSearchCV for hyperparameter tuning


Then commit this as well:

git add models/README.md && git commit -m "Add model documentation" && git push origin main


---

## ✅ Summary (What you now have)

You now have:

- ✔ Correct **Git command** to push `models/`
- ✔ Clear understanding of **what `.joblib` is**
- ✔ Industry-standard explanation suitable for interviews
- ✔ Proper documentation approach for GitHub

---

If you want, I can next:
- prepare a **professional README section just for the model**, or  
- help you **modify `.gitignore` so large ML models are handled properly**.
