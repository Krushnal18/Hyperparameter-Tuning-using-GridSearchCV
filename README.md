# Task - Hyperparameter Tuning using GridSearchCV

## 📌 Objective
The objective of this task is to optimize a machine learning model using hyperparameter tuning and improve its performance using GridSearchCV with cross-validation.

---

## 📊 Dataset Used
Breast Cancer Wisconsin Dataset (from sklearn.datasets)

- Number of samples: 569
- Number of features: 30
- Target classes: Malignant (0) and Benign (1)

---

## 🛠 Tools & Libraries Used
- Python
- Pandas
- Scikit-learn
- Jupyter Notebook / Google Colab

---

## 🚀 Steps Performed

1. Loaded Breast Cancer dataset
2. Split data into training and testing sets (80-20 split)
3. Applied StandardScaler for feature scaling
4. Built a Pipeline (Scaling + SVM)
5. Trained default SVM model
6. Applied GridSearchCV with 5-fold cross-validation
7. Found best hyperparameters
8. Compared default vs tuned model performance

---

## 🔎 Hyperparameters Tuned

- C (Regularization parameter)
- Gamma (Kernel coefficient)
- Kernel (rbf, linear)

