from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix, classification_report,
    recall_score, make_scorer
)
import joblib
import numpy as np

RANDOM_STATE = 42

OBJETIVO = "roc_auc"              # "roc_auc" (recomendado) o "recall_malignant"

data = load_breast_cancer()
X, y = data.data, data.target
target_names = data.target_names  # ["malignant", "benign"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

if OBJETIVO == "roc_auc":
    scoring = "roc_auc"
elif OBJETIVO == "recall_malignant":
    scoring = make_scorer(recall_score, pos_label=0)
else:
    raise ValueError("Usa 'roc_auc' o 'recall_malignant'")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# === 1) SVM (RBF) + escalado ===
svm_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(kernel="rbf", probability=True))  # probability=True para ROC-AUC
])
svm_grid = {
    "clf__C": [0.1, 1, 10, 100],
    "clf__gamma": ["scale", "auto", 0.01, 0.1, 1.0],
    "clf__class_weight": [None, "balanced"],
}

svm_search = GridSearchCV(
    svm_pipe, svm_grid, scoring=scoring, cv=cv, n_jobs=-1, refit=True, verbose=1
)
svm_search.fit(X_train, y_train)

svm_best = svm_search.best_estimator_
svm_proba_test = svm_best.predict_proba(X_test)[:, 1]
svm_pred_test = svm_best.predict(X_test)

svm_acc = accuracy_score(y_test, svm_pred_test)
svm_auc = roc_auc_score(y_test, svm_proba_test)
svm_rec0 = recall_score(y_test, svm_pred_test, pos_label=0)

print("\nSVM (RBF)")
print("Mejores params (CV):", svm_search.best_params_)
print(f"Mejor score CV ({OBJETIVO}): {svm_search.best_score_:.4f}")
print(f"TEST -> Accuracy={svm_acc:.4f} | ROC-AUC={svm_auc:.4f} | Recall maligno(0)={svm_rec0:.4f}")
print("Matriz de confusión (TEST):\n", confusion_matrix(y_test, svm_pred_test))
print("Reporte (TEST):\n", classification_report(y_test, svm_pred_test, target_names=target_names))
joblib.dump(svm_best, "svm_rbf_tuned.joblib")

# 2) RandomForest (sin escalar)
rf_pipe = Pipeline([
    ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
])
rf_grid = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 10, 20],
    "clf__min_samples_split": [2, 5],
    "clf__min_samples_leaf": [1, 2],
    "clf__max_features": ["sqrt", "log2"],
    "clf__class_weight": [None, "balanced"]
}

rf_search = GridSearchCV(
    rf_pipe, rf_grid, scoring=scoring, cv=cv, n_jobs=-1, refit=True, verbose=1
)
rf_search.fit(X_train, y_train)

rf_best = rf_search.best_estimator_
# Para AUC en RF necesitamos probas de clase 1:
rf_proba_test = rf_best.predict_proba(X_test)[:, 1]
rf_pred_test = rf_best.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred_test)
rf_auc = roc_auc_score(y_test, rf_proba_test)
rf_rec0 = recall_score(y_test, rf_pred_test, pos_label=0)

print("\nRandomForest")
print("Mejores params (CV):", rf_search.best_params_)
print(f"Mejor score CV ({OBJETIVO}): {rf_search.best_score_:.4f}")
print(f"TEST -> Accuracy={rf_acc:.4f} | ROC-AUC={rf_auc:.4f} | Recall maligno(0)={rf_rec0:.4f}")
print("Matriz de confusión (TEST):\n", confusion_matrix(y_test, rf_pred_test))
print("Reporte (TEST):\n", classification_report(y_test, rf_pred_test, target_names=target_names))
joblib.dump(rf_best, "rf_tuned.joblib")

# 3) resumen comparativo (TEST)
print("\nRESUMEN COMPARATIVO (TEST)")
print(f"SVM  -> AUC={svm_auc:.4f} | Acc={svm_acc:.4f} | Recall0={svm_rec0:.4f}")
print(f"RF   -> AUC={rf_auc:.4f}  | Acc={rf_acc:.4f}  | Recall0={rf_rec0:.4f}")

# top-10 importancias en RF:
try:
    importances = rf_best.named_steps["clf"].feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    print("\nTop-10 features (RF):")
    for i in top_idx:
        print(f"{data.feature_names[i]} -> {importances[i]:.4f}")
except Exception:
    pass
