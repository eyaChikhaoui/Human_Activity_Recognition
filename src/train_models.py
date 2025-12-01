import time
import numpy as np
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from preprocessing import preprocess_data


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """
    Entraîne un modèle et calcule :
    - Accuracy
    - Précision
    - Recall
    - F1-score
    - Matrice de confusion
    - Temps d'exécution

    Retourne : (acc, precision, recall, f1, cm, runtime)
    """
    start = time.time()
    model.fit(X_train, y_train)
    runtime = time.time() - start

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)

    return acc, precision, recall, f1, cm, runtime


if __name__ == "__main__":
    # -------------------------------
    # 1 — Charger données prétraitées
    # -------------------------------
    X_train, y_train, X_test, y_test, encoder = preprocess_data()

    # -------------------------------
    # 2 — Définir modèles à tester
    # -------------------------------
    models = {
        "SVM (RBF)": SVC(kernel="rbf"),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Random Forest": RandomForestClassifier(n_estimators=200)
    }

    print("\n====== COMPARAISON DES MODÈLES ======\n")

    # -------------------------------
    # 3 — Boucle d'évaluation
    # -------------------------------
    for name, model in models.items():
        print(f"\n--- {name} ---")

        acc, prec, rec, f1, cm, runtime = evaluate_model(
            model, X_train, y_train, X_test, y_test
        )

        print(f"Accuracy   : {acc:.4f}")
        print(f"Précision  : {prec:.4f}")
        print(f"Recall     : {rec:.4f}")
        print(f"F1-score   : {f1:.4f}")
        print(f"Runtime    : {runtime:.3f} sec")

        print("\nMatrice de confusion :")
        print(cm)
        print("\n------------------------------")
