from sklearn.datasets import load_breast_cancer
import pandas as pd

data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df.head(50).to_csv("datos.csv", index=False)   # 50 filas de ejemplo
print("Creado datos.csv")
