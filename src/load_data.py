import os
import pandas as pd


def load_har_data(base_path="../data/UCI HAR Dataset/"):
    """
    Charge le dataset HAR complet :
    * X_train / X_test : features avec noms (561 features uniques)
    * y_train / y_test : labels
    * subject_train / subject_test : ID des participants
    """

    # ------------------------------------
    # 1. Chargement des noms des features
    # ------------------------------------
    features_path = os.path.join(base_path, "features.txt")
    feature_names = pd.read_csv(
        features_path,
        sep=r"\s+",
        header=None,
        usecols=[1]
    )[1].tolist()

    # ------------------------------------
    # 2. Rendre les noms de features uniques
    # ------------------------------------
    def make_unique(names):
        """Ajoute _2, _3 ... si un nom est dupliqué."""
        counts = {}
        unique_list = []

        for name in names:
            if name not in counts:
                counts[name] = 1
                unique_list.append(name)
            else:
                counts[name] += 1
                unique_list.append(f"{name}_{counts[name]}")

        return unique_list

    feature_names = make_unique(feature_names)

    # ------------------------------------
    # 3. Chargement des fichiers TRAIN
    # ------------------------------------
    X_train = pd.read_csv(
        os.path.join(base_path, "train", "X_train.txt"),
        sep=r"\s+",
        header=None,
        names=feature_names
    )

    y_train = pd.read_csv(
        os.path.join(base_path, "train", "y_train.txt"),
        sep=r"\s+",
        header=None,
        names=["activity"]
    )

    subject_train = pd.read_csv(
        os.path.join(base_path, "train", "subject_train.txt"),
        sep=r"\s+",
        header=None,
        names=["subject"]
    )

    # ------------------------------------
    # 4. Chargement des fichiers TEST
    # ------------------------------------
    X_test = pd.read_csv(
        os.path.join(base_path, "test", "X_test.txt"),
        sep=r"\s+",
        header=None,
        names=feature_names
    )

    y_test = pd.read_csv(
        os.path.join(base_path, "test", "y_test.txt"),
        sep=r"\s+",
        header=None,
        names=["activity"]
    )

    subject_test = pd.read_csv(
        os.path.join(base_path, "test", "subject_test.txt"),
        sep=r"\s+",
        header=None,
        names=["subject"]
    )

    # ------------------------------------
    # Retour
    # ------------------------------------
    return X_train, y_train, subject_train, X_test, y_test, subject_test


# ----------------------------------------------------
# Test simple si lancé directement
# ----------------------------------------------------
if __name__ == "__main__":
    X_train, y_train, subject_train, X_test, y_test, subject_test = load_har_data()

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("Unique activity labels:", y_train["activity"].unique())
