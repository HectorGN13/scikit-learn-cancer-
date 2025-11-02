import joblib, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer

# 1) carga modelo (pipeline) y umbral si existe
MODELO_PATH = "svm_rbf_tuned.joblib"          # Modelo campeón
UMBRAL_PATH = "umbral.txt"                    # Paso 4B

def cargar_umbral(defecto=0.5):
    try:
        with open(UMBRAL_PATH) as f:
            return float(f.read().strip())
    except Exception:
        return defecto

def main(csv_path):
    data = load_breast_cancer()
    cols = list(data.feature_names)

    df = pd.read_csv(csv_path)
    # Comprueba columnas
    if set(df.columns) != set(cols):
        raise ValueError("El CSV debe tener EXACTAMENTE estas columnas:\n" + ", ".join(cols))

    X = df[cols].to_numpy(dtype=float)

    modelo = joblib.load(MODELO_PATH)
    t = cargar_umbral(0.5)  # si no hay archivo, usa 0.5

    prob_benigno = modelo.predict_proba(X)[:, 1]
    pred = (prob_benigno >= t).astype(int)

    out = df.copy()
    out["prob_benigno"] = prob_benigno
    out["pred"] = pred           # 0=maligno, 1=benigno
    out.to_csv("predicciones.csv", index=False)
    print(f"Listo: guardado en predicciones.csv (umbral={t:.2f})")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Uso: python inferir_desde_csv.py datos.csv")
        sys.exit(1)
    main(sys.argv[1])
