from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, confusion_matrix,
    recall_score, make_scorer
)
import joblib
import numpy as np

RANDOM_STATE = 42

# OBJETIVO = "roc_auc"
OBJETIVO = "recall_malignant"

# 1) Datos y split (estratificado, reproducible)
data = load_breast_cancer()
X, y = data.data, data.target
target_names = data.target_names  # ["malignant", "benign"] (0=maligno, 1=benigno)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# 2) Pipeline: escalado + modelo
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))
])

# 3) Rejilla de hiperparámetros
# Nota: 'l1' solo es válido con 'liblinear' (o 'saga'); 'lbfgs' solo con 'l2'.
param_grid = [
    {
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs", "liblinear"],
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__class_weight": [None, "balanced"],
    },
    {
        "clf__penalty": ["l1"],
        "clf__solver": ["liblinear"],
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__class_weight": [None, "balanced"],
    },
]

# 4) Scoring (métrica de selección en la CV)
if OBJETIVO == "roc_auc":
    scoring = "roc_auc"
    modelo_path = "logreg_tuned_auc.joblib"
elif OBJETIVO == "recall_malignant":
    # La clase maligna es 0 -> pos_label=0 para medir su recall
    scoring = make_scorer(recall_score, pos_label=0)
    modelo_path = "logreg_tuned_recall_malignant.joblib"
else:
    raise ValueError("OBJETIVO debe ser 'roc_auc' o 'recall_malignant'")

# 5) Cross-Validation en el TRAIN
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

grid = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring=scoring,
    cv=cv,
    n_jobs=-1,
    refit=True,                   # reentrena con los mejores parámetros en el train
    verbose=1
)

grid.fit(X_train, y_train)

print("\n=== RESULTADOS DEL TUNING (CV sobre TRAIN) ===")
print("Mejores parámetros:", grid.best_params_)
print(f"Mejor score CV ({OBJETIVO}): {grid.best_score_:.4f}")

best_model = grid.best_estimator_

# 6) Evaluación final en TEST (nunca usado en tuning)
y_pred = best_model.predict(X_test)
y_proba = best_model.predict_proba(X_test)[:, 1]  # prob de clase 1 (benigno)

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

recall_benign = recall_score(y_test, y_pred, pos_label=1)
recall_malign = recall_score(y_test, y_pred, pos_label=0)

print("\n=== MÉTRICAS EN TEST ===")
print(f"Accuracy:  {acc:.4f}")
print(f"ROC-AUC:   {auc:.4f}")
print(f"Recall benigno (clase 1):  {recall_benign:.4f}")
print(f"Recall maligno (clase 0):  {recall_malign:.4f}")

print("\nMatriz de confusión (filas=real, cols=pred):")
print(confusion_matrix(y_test, y_pred))

print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred, target_names=target_names))

# 7) Guardar mejor modelo
joblib.dump(best_model, modelo_path)
print(f"\nModelo guardado en: {modelo_path}")
