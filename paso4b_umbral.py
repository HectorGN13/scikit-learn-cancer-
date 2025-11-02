from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score, roc_auc_score,
    precision_score, recall_score, f1_score
)
import numpy as np
import joblib
import os

RANDOM_STATE = 42

RECALL_OBJETIVO_MALIGNO = 0.99
PASO_UMBRAL = 0.005

# 1) Datos y split train/test
data = load_breast_cancer()
X, y = data.data, data.target
target_names = data.target_names    # ["malignant", "benign"] (0/1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# 2) intenta cargar un modelo ya tuneado del paso 4
posibles_modelos = [
    "logreg_tuned_recall_malignant.joblib",
    "logreg_tuned_auc.joblib",
    "baseline_logreg.joblib",
]
modelo = None
for ruta in posibles_modelos:
    if os.path.exists(ruta):
        try:
            modelo = joblib.load(ruta)
            print(f"Cargado modelo: {ruta}")
            break
        except Exception:
            pass

if modelo is None:
    print("No encontré modelos guardados. Entrenando baseline (scaler + LogisticRegression)...")
    modelo = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))
    ])
    modelo.fit(X_train, y_train)
    joblib.dump(modelo, "baseline_logreg.joblib")
    print("Baseline guardado en baseline_logreg.joblib")

# 3) Reserva VALIDACIÓN dentro de TRAIN para elegir umbral (sin tocar TEST)
X_subtrain, X_valid, y_subtrain, y_valid = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
)

# Reentrena el modelo sobre SUB-TRAIN para elegir umbral con VALID
modelo.fit(X_subtrain, y_subtrain)

# Probabilidades de BENIGNO (clase 1) en validación
proba_valid = modelo.predict_proba(X_valid)[:, 1]

# 4) Barrido de umbrales
def eval_umbral(y_true, proba_benigno, umbral):
    # pred = 1 (benigno) si proba>=umbral, si no 0 (maligno)
    y_pred = (proba_benigno >= umbral).astype(int)
    # Métricas para la clase maligna (0)
    rec0 = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    pre0 = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    f10 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    # Conteos de FP/FN para entender trade-off
    cm = confusion_matrix(y_true, y_pred)
    # cm = [[TN, FP],
    #       [FN, TP]]
    TN, FP, FN, TP = cm.ravel()
    return {
        "t": umbral, "recall0": rec0, "precision0": pre0, "f1_0": f10,
        "FP": int(FP), "FN": int(FN), "TN": int(TN), "TP": int(TP)
    }

umbrales = np.arange(0.0, 1.0 + 1e-9, PASO_UMBRAL)
resultados = [eval_umbral(y_valid, proba_valid, t) for t in umbrales]

# 4a) Filtra candidatos que cumplen el RECALL objetivo de maligno
candidatos = [r for r in resultados if r["recall0"] >= RECALL_OBJETIVO_MALIGNO]

if candidatos:
    # Entre los que cumplen el recall, elige el de MENOS FP; si empata, mayor precision0; si empata, mayor t
    candidatos.sort(key=lambda r: (r["FP"], -r["precision0"], -r["t"]))
    mejor = candidatos[0]
    razon = f"Cumple recall0≥{RECALL_OBJETIVO_MALIGNO} y minimiza FP"
else:
    # Si nadie llega al recall objetivo, elige el de mayor recall0; si empata, menos FP; si empata, mayor t
    resultados.sort(key=lambda r: (-r["recall0"], r["FP"], -r["t"]))
    mejor = resultados[0]
    razon = f"No hay umbral con recall0≥{RECALL_OBJETIVO_MALIGNO}; elegimos el de mayor recall0"

print("\nELECCIÓN DE UMBRAL (en VALIDACIÓN)")
print(razon)
print(f"Umbral elegido t* = {mejor['t']:.2f}")
print(f"VAL  recall0={mejor['recall0']:.3f}  precision0={mejor['precision0']:.3f}  f1_0={mejor['f1_0']:.3f}  FP={mejor['FP']}  FN={mejor['FN']}")

# 5) Reentrena el modelo en el TRAIN y evalúa en TEST con t*
modelo.fit(X_train, y_train)

proba_test = modelo.predict_proba(X_test)[:, 1]
t_star = mejor["t"]
y_pred_test = (proba_test >= t_star).astype(int)

cm_test = confusion_matrix(y_test, y_pred_test)
TN, FP, FN, TP = cm_test.ravel()

acc = accuracy_score(y_test, y_pred_test)
auc = roc_auc_score(y_test, proba_test)   # AUC no depende del umbral
rec0 = recall_score(y_test, y_pred_test, pos_label=0)
pre0 = precision_score(y_test, y_pred_test, pos_label=0)
f10 = f1_score(y_test, y_pred_test, pos_label=0)

print("\nMÉTRICAS EN TEST con el umbral t*")
print("Matriz de confusión [ [TN FP] [FN TP] ]:")
print(cm_test)
print(f"Accuracy:             {acc:.4f}")
print(f"ROC-AUC (umbral-ind): {auc:.4f}")
print(f"Recall maligno  (0):  {rec0:.4f}")
print(f"Precision maligno(0): {pre0:.4f}")
print(f"F1 maligno       (0): {f10:.4f}")

print("\nDesglose TEST -> TN:", TN, " FP:", FP, " FN:", FN, " TP:", TP)
print(f"Umbral usado t* = {t_star:.2f}")

# 6) Guardar modelo y umbral para inferencia futura
joblib.dump(modelo, "modelo_umbralizado.joblib")
with open("umbral.txt", "w") as f:
    f.write(str(t_star))
print("\nGuardado: modelo_umbralizado.joblib y umbral.txt")

# 7) función de inferencia usando el umbral
def predecir_con_umbral(X_nuevo):
    m = joblib.load("modelo_umbralizado.joblib")
    with open("umbral.txt") as f:
        t = float(f.read().strip())
    p_benigno = m.predict_proba(X_nuevo)[:, 1]
    pred = (p_benigno >= t).astype(int)
    return pred, p_benigno

