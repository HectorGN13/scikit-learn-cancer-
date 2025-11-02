from sklearn.datasets import load_breast_cancer

# 1) Cargar dataset
data = load_breast_cancer()

# 2) Separar features (X) y etiquetas (y)
X, y = data.data, data.target
feature_names = data.feature_names
target_names = data.target_names                # ['malignant' 'benign']

# 3) Info básica
print("Nº muestras:", X.shape[0])               # filas
print("Nº características:", X.shape[1])        # columnas
print("Clases disponibles:", list(target_names))
print("Primeras 5 features:", list(feature_names[:5]))


"""
load_breast_cancer() de scikit-learn trae un dataset real (diagnóstico de cáncer de mama).

Separamos:
X → las features (características numéricas) con forma (n_muestras, n_features) → típicamente (569, 30).
y → las etiquetas (clase 0/1): malignant vs benign.

meta-info:
feature_names: nombres de las 30 variables.
target_names: nombres de las clases (orden puede ser ['malignant', 'benign']).

Para qué sirve:
Confirmar que tenemos datos (tamaño y estructura).
Ver dimensionalidad (cuántas variables vamos a usar).
Entender qué estamos prediciendo (clasificación binaria 0/1).

Idea clave:
En ML siempre trabajamos con el par (X, y):
X = información para aprender (input).
y = lo que queremos predecir (output/verdad).
"""