import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# Limite le nombre de CPU utilisés (optionnel)
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# Mapping activités
activity_labels = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}


# ---------------------------------------------------------
# Chargement du dataset HAR
# ---------------------------------------------------------
def load_har_dataset(base_path="../data/UCI HAR Dataset"):
    """Charge les fichiers HAR : X_train, y_train, X_test, y_test."""
    def load_file(path):
        return pd.read_csv(path, header=None, sep=r"\s+")

    X_train = load_file(os.path.join(base_path, "train", "X_train.txt"))
    y_train = load_file(os.path.join(base_path, "train", "y_train.txt"))

    X_test = load_file(os.path.join(base_path, "test", "X_test.txt"))
    y_test = load_file(os.path.join(base_path, "test", "y_test.txt"))

    return X_train, y_train.values.ravel(), X_test, y_test.values.ravel()


# ---------------------------------------------------------
# Pré-traitement (scaling)
# ---------------------------------------------------------
def preprocess_data(X_train, X_test):
    """Normalise les features avec StandardScaler."""
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, scaler


# ---------------------------------------------------------
# Entraînement + Évaluation d’un modèle
# ---------------------------------------------------------
def train_and_evaluate(model, model_name, X_train, y_train, X_test, y_test):
    print(f"\n=== Training {model_name} ===")

    start_time = time.time()
    model.fit(X_train, y_train)
    runtime = time.time() - start_time

    y_pred = model.predict(X_test)

    results = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1": f1_score(y_test, y_pred, average="macro"),
        "Runtime": runtime,
        "ConfusionMatrix": confusion_matrix(y_test, y_pred),
    }

    # Affichage de quelques prédictions
    print("Sample predictions:", y_pred[:10])
    print("Sample activity names:", [activity_labels[int(i)] for i in y_pred[:10]])

    return results, model


# ---------------------------------------------------------
# Plot : Matrice de confusion
# ---------------------------------------------------------
def plot_confusion_matrix(cm, labels, title, save_path):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    plt.xticks(np.arange(len(labels)), labels, rotation=45)
    plt.yticks(np.arange(len(labels)), labels)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ---------------------------------------------------------
# Plot : Comparaison des modèles
# ---------------------------------------------------------
def plot_model_comparison(df, save_path):
    metrics = ["Accuracy", "Precision", "Recall", "F1"]

    plt.figure(figsize=(10, 6))
    for metric in metrics:
        plt.plot(df["Model"], df[metric], marker="o", label=metric)

    plt.title("Model Comparison Metrics")
    plt.xlabel("Models")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    print("Loading HAR dataset...")
    X_train, y_train, X_test, y_test = load_har_dataset()

    print("Preprocessing...")
    X_train, X_test, scaler = preprocess_data(X_train, X_test)

    os.makedirs("../outputs", exist_ok=True)
    os.makedirs("../models", exist_ok=True)

    models = [
        (SVC(kernel="rbf"), "SVM"),
        (KNeighborsClassifier(n_neighbors=7), "KNN"),
        (RandomForestClassifier(n_estimators=120), "RandomForest"),
    ]

    results_list = []

    for model, name in models:
        results, trained_model = train_and_evaluate(
            model, name, X_train, y_train, X_test, y_test
        )
        results_list.append(results)

        # Sauvegarde du modèle
        pickle.dump(trained_model, open(f"../models/{name}.pkl", "wb"))

        # Sauvegarde matrice de confusion
        plot_confusion_matrix(
            results["ConfusionMatrix"],
            labels=[1, 2, 3, 4, 5, 6],
            title=f"Confusion Matrix - {name}",
            save_path=f"../outputs/confusion_{name}.png",
        )

    # Export résultats
    df = pd.DataFrame(results_list)
    df.to_csv("../outputs/model_comparison.csv", index=False)

    # Plot comparatif
    plot_model_comparison(df, "../outputs/model_metrics.png")

    # Save scaler
    pickle.dump(scaler, open("../models/scaler.pkl", "wb"))

    print("\nDONE!")
    print("Models saved in models/")
    print("Results saved in outputs/")
    print(df)


if __name__ == "__main__":
    main()
