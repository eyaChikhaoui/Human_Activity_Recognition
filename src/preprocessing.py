import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from load_data import load_har_data


def preprocess_data():
    """
    Préprocessage du dataset HAR :
    - Normalisation (StandardScaler)
    - Encodage des labels
    - Conversion en numpy arrays

    Retourne :
        X_train_scaled, y_train_enc,
        X_test_scaled,  y_test_enc,
        encoder
    """

    # -----------------------
    # 1 — Charger le dataset
    # -----------------------
    X_train, y_train, subject_train, X_test, y_test, subject_test = load_har_data()

    # -----------------------
    # 2 — Normalisation
    # -----------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -----------------------
    # 3 — Encodage des labels
    # -----------------------
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train["activity"])
    y_test_enc = encoder.transform(y_test["activity"])

    # -----------------------
    # 4 — Conversion en numpy
    # -----------------------
    X_train_scaled = np.array(X_train_scaled)
    X_test_scaled = np.array(X_test_scaled)

    return X_train_scaled, y_train_enc, X_test_scaled, y_test_enc, encoder


# ----------------------------------------------------------
# Test simple si le fichier est exécuté directement
# ----------------------------------------------------------
if __name__ == "__main__":
    X_train, y_train, X_test, y_test, enc = preprocess_data()

    print("\n=== Preprocessing HAR Dataset ===")
    print("X_train shape :", X_train.shape)
    print("X_test  shape :", X_test.shape)
    print("y_train sample:", y_train[:10])
    print("Labels encodés:", list(enc.classes_))
