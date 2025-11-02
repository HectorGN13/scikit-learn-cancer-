from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import numpy as np

# 1) Datos
data = load_breast_cancer()
X, y = data.data, data.target

# 2) Split estratificado (mantiene proporción de clases)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,            # 20% para test
    stratify=y,               # conservar proporciones de clases
    random_state=42           # reproducible
)

# 3) Tamaños
print("X_train:", X_train.shape)       # esperable ~ (455, 30)
print("X_test: ", X_test.shape)        # esperable ~ (114, 30)


# 4) Reparto de clases (0/1) en cada split
def resumen_clases(nombre, y_vec):
    valores, conteos = np.unique(y_vec, return_counts=True)
    total = y_vec.shape[0]
    print(f"{nombre}: ", end="")
    for v, c in zip(valores, conteos):
        pct = 100.0 * c / total
        print(f"clase {v} -> {c} ({pct:.1f}%)  ", end="")
    print()


resumen_clases("Train", y_train)
resumen_clases("Test ", y_test)


"""
Partir los datos en:
Train (80%) → para aprender el modelo.
Test (20%) → para evaluar al final con datos “nuevos”.

Usar stratify=y para mantener la misma proporción de clases en train y test (evita que el test quede desbalanceado).
Poner random_state=42 para que la división sea reproducible (siempre obtienes el mismo split).

Idea clave:
Evita data leakage (contaminación): si entrenas y evalúas en los mismos datos, la métrica se infla y te engaña.
La estratificación hace que la evaluación sea justa cuando hay clases desbalanceadas.
Con random_state podrás repetir resultados y comparar cambios.


Formas aproximadas: X_train ~(455, 30) y X_test ~(114, 30).
Porcentajes de clases muy parecidos en train y test.
"""