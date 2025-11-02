from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import numpy as np

RANDOM_STATE = 42

# 1) Datos y split (estratificado)
data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# 2) Pipeline = escalado (fit SOLO con train) + modelo
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])

# 3) Entrenar en train
pipe.fit(X_train, y_train)

# 4) Evaluar en test (datos nunca vistos)
y_pred = pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)

# Para ROC-AUC necesitamos probabilidades de clase positiva
y_proba = pipe.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_proba)

print(f"Accuracy (test): {acc:.4f}")
print(f"ROC-AUC  (test): {auc:.4f}")
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))
print("Reporte de clasificación:\n", classification_report(y_test, y_pred, target_names=data.target_names))

# 5) Guardar el modelo entrenado
joblib.dump(pipe, "baseline_logreg.joblib")
print("Modelo guardado en baseline_logreg.joblib")

# 6) Ejemplo rápido de inferencia (con 3 muestras de test)
ejemplo = X_test[:3]
preds = pipe.predict(ejemplo)
probs = pipe.predict_proba(ejemplo)[:, 1]
print("Predicciones ejemplo (0=maligno,1=benigno):", preds.tolist())
print("Probabilidades de 'benigno':", [round(p, 3) for p in probs])


'''
Pipeline con dos pasos:
StandardScaler() → estandariza cada variable: 
le resta su media y divide por su desviación estándar usando SOLO el train (media≈0, std≈1). 
Mejora la convergencia y evita que variables con números grandes dominen.

LogisticRegression() → clasificador lineal que calcula una combinación lineal de las features y la pasa por una sigmoide para dar probabilidad de clase. 
Lleva regularización L2 por defecto (evita sobreajuste). max_iter=1000 es para que el optimizador converja sin avisos.

El Pipeline es clave: 
al hacer .fit(X_train, y_train) el scaler se ajusta sólo con train y se guarda; 
luego al predecir en test, aplica ese mismo escalado sin “aprender” del test. 
Así evitas fuga de datos.


Accuracy (test): proporción de aciertos 
(TP+TN)/N. Útil como foto rápida, pero puede engañar si hay clases desbalanceadas.
ROC-AUC (test): mide la capacidad de ordenar casos positivos por encima de negativos para todos los umbrales.

0.5 = azar, 1.0 = perfecto. Es más robusta que accuracy porque no depende de un umbral fijo.

Matriz de confusión:
Filas = realidad, columnas = predicción.
Con este dataset: normalmente 0=malignant (maligno) y 1=benign (benigno).
Importa fijarse en FN de la clase maligna (falsos negativos): son “malignos” que el modelo llama “benignos”.
Classification report: precision, recall y f1 por clase.
En contexto médico, recall de “malignant” es crucial (minimizar falsos negativos).
En este dataset el baseline suele dar accuracy y AUC altas (≈0.9–0.98), lo que te confirma que el pipeline está bien y tienes un punto de partida fiable.


joblib.dump(pipe, "baseline_logreg.joblib") → se guarda todo el Pipeline (escalado + modelo).
Ventaja: en inferencia cargas ese archivo y ya incluye el scaler correcto.
Puedes hacer predict/predict_proba sobre nuevos datos sin re-entrenar ni re-escalar a mano.


Proceso correcto = split → Pipeline (preprocesado dentro) → fit en train → métricas en test.
Nada de ajustar usando el test. Ese orden te protege de métricas infladas y te da una medida real de generalización.
'''