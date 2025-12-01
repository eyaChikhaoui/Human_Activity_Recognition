import pandas as pd
import matplotlib.pyplot as plt
from load_data import load_har_data


def plot_activity_distribution(y_train):
    """Tracer la distribution des activités dans l'ensemble d'entraînement."""
    plt.figure(figsize=(8, 5))
    y_train["activity"].value_counts().plot(kind="bar", color="skyblue")

    plt.title("Répartition des activités (Train Set)", fontsize=14)
    plt.xlabel("Activité")
    plt.ylabel("Nombre d'échantillons")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_time_series(X_train):
    """Tracer quelques signaux de l'accéléromètre."""
    plt.figure(figsize=(14, 6))

    plt.plot(X_train["tBodyAcc-mean()-X"][:300], label="tBodyAcc-mean()-X")
    plt.plot(X_train["tBodyAcc-mean()-Y"][:300], label="tBodyAcc-mean()-Y")
    plt.plot(X_train["tBodyAcc-mean()-Z"][:300], label="tBodyAcc-mean()-Z")

    plt.title("Signaux de l'accéléromètre (300 premières valeurs)", fontsize=14)
    plt.xlabel("Index")
    plt.ylabel("Valeur")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    """Exécute l’analyse exploratoire (EDA) des données HAR."""
    X_train, y_train, subject_train, X_test, y_test, subject_test = load_har_data()

    print("===== EDA =====")
    print("\nTrain shape :", X_train.shape)
    print("Test shape  :", X_test.shape)

    print("\nAperçu des features :")
    print(X_train.head())

    # 1 — Distribution des activités
    plot_activity_distribution(y_train)

    # 2 — Visualisation de signaux
    plot_time_series(X_train)


if __name__ == "__main__":
    main()
