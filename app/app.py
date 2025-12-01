# app/app.py
# Interface Streamlit — VERSION PRO FINALE (FR)
# Nettoyée, commentaires en français, corrections des bugs widget IDs & logique upload

import os
import sys
import subprocess
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# -------------------------
# Configuration Streamlit
# -------------------------
st.set_page_config(page_title="HAR Dashboard", layout="wide")

# -------------------------
# Style CSS (Dark minimal)
# -------------------------
st.markdown("""
<style>
    .stApp { background-color: #0e0e0e; color: #e0e0e0; }
    section[data-testid="stSidebar"] { background-color: #161616; border-right:1px solid #333; }
    .stButton > button, .stDownloadButton > button { border-radius:6px; }
    div[data-testid="stFileUploader"] { border: 1px dashed #444; background-color:#161616; padding:8px; border-radius:6px; }
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMarkdown"] { color: #cfcfcf; }
    div[data-testid="stDataFrame"] { background: #131313; border:1px solid #2b2b2b; }
    textarea { background: #1a1a1a !important; color:#fff !important; border:1px solid #333 !important; }
</style>
""", unsafe_allow_html=True)

# -------------------------
# Matplotlib dark style (global)
# -------------------------
plt.style.use('dark_background')

# -------------------------
# 1) Fonctions utilitaires — chemins
# -------------------------
def path_models_dir():
    """Retourne le chemin vers models/"""
    return os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "models"))

def path_outputs_dir():
    """Retourne le chemin vers outputs/"""
    return os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs"))

def path_data_UCI():
    """
    Retourne le chemin vers 'UCI HAR Dataset'.
    Gère deux variantes: dataset au niveau data/ ou imbriqué dans 'UCI HAR Dataset/UCI HAR Dataset'.
    """
    base = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "UCI HAR Dataset"))
    alt = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "UCI HAR Dataset", "UCI HAR Dataset"))
    if os.path.exists(base):
        return base
    if os.path.exists(alt):
        return alt
    return None

# -------------------------
# 2) Fonctions utilitaires — chargement des modèles / ressources
# -------------------------
def load_models():
    """Charge les modèles (KNN, SVM, RandomForest) depuis models/ si existants."""
    mdl_dir = path_models_dir()
    mapping = {
        "K-Nearest Neighbors": "KNN.pkl",
        "Support Vector Machine": "SVM.pkl",
        "Random Forest": "RandomForest.pkl"
    }
    loaded = {}
    for name, fname in mapping.items():
        p = os.path.join(mdl_dir, fname)
        if os.path.exists(p):
            try:
                loaded[name] = joblib.load(p)
            except Exception as e:
                st.warning(f"Impossible de charger {fname} : {e}")
    return loaded

def load_scaler():
    """Charge scaler.pkl si présent."""
    p = os.path.join(path_models_dir(), "scaler.pkl")
    if os.path.exists(p):
        try:
            return joblib.load(p)
        except Exception as e:
            st.error(f"Erreur en chargeant scaler.pkl : {e}")
    return None

def load_model_comparison():
    """Charge le CSV de comparaison si présent."""
    p = os.path.join(path_outputs_dir(), "model_comparison.csv")
    if os.path.exists(p):
        try:
            return pd.read_csv(p)
        except Exception as e:
            st.warning(f"Impossible de lire model_comparison.csv : {e}")
    return None

def load_confusion_image(model_name):
    """Renvoie le chemin vers l'image de la matrice de confusion si existante."""
    fname = f"confusion_{model_name.replace(' ', '')}.png"
    p = os.path.join(path_outputs_dir(), fname)
    return p if os.path.exists(p) else None

def load_metrics_image():
    """Renvoie le chemin vers model_metrics.png si trouvé."""
    p = os.path.join(path_outputs_dir(), "model_metrics.png")
    return p if os.path.exists(p) else None

# -------------------------
# 3) Fonctions utilitaires — lecture / prédiction
# -------------------------
def read_X_file(path_or_file_like):
    """
    Lit un fichier X_test.txt ou X_train.txt ; accepte un path (str) ou file-like (UploadedFile).
    Essaie delim_whitespace puis sep regex.
    """
    try:
        return pd.read_csv(path_or_file_like, header=None, delim_whitespace=True)
    except Exception:
        try:
            return pd.read_csv(path_or_file_like, header=None, sep=r"\s+")
        except Exception as e:
            raise e

def predict_dataframe(models_dict, scaler, df):
    """
    Prédit sur un DataFrame (n_samples, 561).
    Retourne dict: { model_name: {"pred": array, "probs": array_or_None} }
    """
    results = {}
    for name, model in models_dict.items():
        try:
            Xs = df.values
            if scaler is not None:
                Xs = scaler.transform(Xs)
        except Exception as e:
            raise Exception(f"Erreur lors du scaling des données : {e}")
        preds = model.predict(Xs)
        probs = None
        if hasattr(model, "predict_proba"):
            try:
                probs = model.predict_proba(Xs)
            except Exception:
                probs = None
        elif hasattr(model, "decision_function"):
            try:
                scores = model.decision_function(Xs)
                if scores.ndim == 1:
                    scores = np.vstack([-scores, scores]).T
                exp = np.exp(scores - np.max(scores, axis=1, keepdims=True))
                probs = exp / np.sum(exp, axis=1, keepdims=True)
            except Exception:
                probs = None
        results[name] = {"pred": preds, "probs": probs}
    return results

def preds_to_df(results_dict, labels_map):
    """
    Transforme results_dict en DataFrame lisible.
    columns: <model>_pred_num, <model>_pred_label, <model>_prob_1, ...
    """
    models_list = list(results_dict.keys())
    if len(models_list) == 0:
        return pd.DataFrame()
    n = len(results_dict[models_list[0]]["pred"])
    df = pd.DataFrame(index=range(n))
    for name in models_list:
        df[f"{name}_pred_num"] = results_dict[name]["pred"]
        df[f"{name}_pred_label"] = df[f"{name}_pred_num"].map(labels_map)
        probs = results_dict[name]["probs"]
        if probs is not None:
            for j in range(probs.shape[1]):
                df[f"{name}_prob_{j+1}"] = probs[:, j]
    return df

# -------------------------
# 4) Fonction utilitaire — lancer le script d'entraînement
# -------------------------
def run_training_script(timeout=3600):
    """
    Exécute src/evaluate.py (ou src/train_models.py) et retourne (success_bool, output_text).
    Timeout en secondes (défaut 3600s).
    """
    script1 = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "src", "evaluate.py"))
    script2 = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "src", "train_models.py"))
    script = script1 if os.path.exists(script1) else (script2 if os.path.exists(script2) else None)
    if script is None:
        return False, "Aucun script d'entraînement trouvé (evaluate.py / train_models.py)."
    cmd = [sys.executable, script]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = proc.stdout + "\n" + proc.stderr
        return proc.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, "Execution timeout (>1h)."
    except Exception as e:
        return False, str(e)

# -------------------------
# 5) Mappings d'activités (FR)
# -------------------------
activity_labels = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING"
}
activity_labels_fr = {
    1: "Marche",
    2: "Monter escaliers",
    3: "Descendre escaliers",
    4: "Assis",
    5: "Debout",
    6: "Allongé"
}

# -------------------------
# 6) Chargement initial
# -------------------------
models = load_models()            # dictionnaire des modèles (chargé une fois)
scaler = load_scaler()            # scaler si présent
metrics_df = load_model_comparison()
base_data = path_data_UCI()

# -------------------------
# 7) UI : sidebar navigation
# -------------------------
st.sidebar.title("MENU")
page = st.sidebar.radio("Navigation", [
    "Accueil",
    "Charger modèle",
    "Comparaison modèles",
    "Explorer signaux",
    "Entraîner modèles",
    "Prédiction Live",
    "Aide / Documentation"
], key="main_nav")

# -------------------------
# PAGE: Accueil
# -------------------------
if page == "Accueil":
    st.title("Human Activity Recognition")
    st.subheader("Dashboard de Classification")
    st.markdown("**But :** prédire l'activité humaine (Walking, Sitting, ...) à partir des caractéristiques extraites du jeu UCI HAR.")
    st.markdown("---")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.header("Fonctionnalités principales")
        st.write("""
        - Charger / comparer modèles (SVM, KNN, RandomForest).
        - Visualiser signaux inertiels (accéléromètre / gyroscope).
        - Lancer entraînement depuis l'interface.
        - Prédire en local (ligne unique ou fichier X_test complet).
        """)
        st.info("Remarque : modèles et scaler doivent être présents dans le dossier `models/` (SVM.pkl, KNN.pkl, RandomForest.pkl, scaler.pkl).")
    with col2:
        img_metrics = load_metrics_image()
        if img_metrics:
            st.image(img_metrics, caption="Comparaison (visualisation globale)", use_container_width=True)
        else:
            st.warning("Aucune image model_metrics.png trouvée dans outputs/.")

# -------------------------
# PAGE: Charger modèle
# -------------------------
elif page == "Charger modèle":
    st.title("Gestion des Modèles")
    st.write("Sélectionner un modèle et voir un aperçu du X_test si disponible.")
    if len(models) == 0:
        st.error("Aucun modèle détecté dans models/. Utilisez 'Entraîner modèles' pour en créer.")
    else:
        model_choice = st.selectbox("Modèle disponible :", list(models.keys()), key="chooser_model")
        mdl = models[model_choice]
        st.write("Informations sur le modèle sélectionné :")
        st.write(mdl)
        x_test_path = os.path.join(base_data, "test", "X_test.txt") if base_data else None
        if x_test_path and os.path.exists(x_test_path):
            try:
                dfx = read_X_file(x_test_path)
                st.markdown("**Aperçu X_test (5 premières lignes)**")
                st.dataframe(dfx.head(5))
                st.info("Utilisez l'onglet 'Prédiction Live' pour lancer des prédictions sur ce fichier.")
            except Exception as e:
                st.warning(f"Erreur lecture X_test : {e}")

# -------------------------
# PAGE: Comparaison modèles
# -------------------------
elif page == "Comparaison modèles":
    st.title("Benchmarks des Modèles")
    if metrics_df is None:
        st.warning("Fichier outputs/model_comparison.csv introuvable. Entraînez d'abord les modèles.")
    else:
        st.markdown("### Tableau des métriques")
        st.dataframe(metrics_df)
        st.markdown("### Comparaison graphique")
        metrics_show = ["Accuracy", "Precision", "Recall", "F1"]
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6']
        for idx, m in enumerate(metrics_show):
            if m in metrics_df.columns:
                ax.plot(metrics_df["Model"], metrics_df[m], marker='o', linewidth=2, label=m, color=colors[idx % len(colors)])
        ax.set_ylim(0, 1.05)
        ax.grid(True, color='#333333', linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False)
        st.pyplot(fig)
        st.markdown("### Matrices de confusion")
        cols = st.columns(3)
        model_names = ["KNN", "SVM", "RandomForest"]
        for idx, name in enumerate(model_names):
            with cols[idx]:
                img = load_confusion_image(name)
                if img:
                    st.image(img, caption=name, use_container_width=True)
                else:
                    st.caption(f"Image confusion pour {name} non trouvée.")

# -------------------------
# PAGE: Explorer signaux
# -------------------------
elif page == "Explorer signaux":
    st.title("Explorer les Signaux Inertiels")
    st.write("Visualisation des fenêtres (128 points) d'accélération et de gyroscope.")
    if base_data is None:
        st.error("Dossier UCI HAR Dataset introuvable dans data/.")
    else:
        needed = ["body_acc_x_train.txt", "body_acc_y_train.txt", "body_acc_z_train.txt",
                  "body_gyro_x_train.txt", "body_gyro_y_train.txt", "body_gyro_z_train.txt"]
        available = all(os.path.exists(os.path.join(base_data, "train", "Inertial Signals", f)) for f in needed)
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            split = st.selectbox("Split", ["train", "test"], key="split_signals")
        if not available:
            st.warning("Fichiers inertiels manquants dans data/.../Inertial Signals.")
        else:
            def load_signal_file(split_loc, fname):
                p = os.path.join(base_data, split_loc, "Inertial Signals", fname)
                return pd.read_csv(p, sep=r"\s+", header=None).values
            subj_p = os.path.join(base_data, split, f"subject_{split}.txt")
            y_p = os.path.join(base_data, split, f"y_{split}.txt")
            subjects = pd.read_csv(subj_p, header=None).values.ravel()
            labels = pd.read_csv(y_p, header=None).values.ravel()
            body_acc_x = load_signal_file(split, f"body_acc_x_{split}.txt")
            body_acc_y = load_signal_file(split, f"body_acc_y_{split}.txt")
            body_acc_z = load_signal_file(split, f"body_acc_z_{split}.txt")
            body_gyro_x = load_signal_file(split, f"body_gyro_x_{split}.txt")
            body_gyro_y = load_signal_file(split, f"body_gyro_y_{split}.txt")
            body_gyro_z = load_signal_file(split, f"body_gyro_z_{split}.txt")
            uniq_subj = np.unique(subjects)
            with c2:
                sel_subj = st.selectbox("Sujet ID", uniq_subj, key="sel_subj")
            uniq_act = np.unique(labels)
            with c3:
                sel_act = st.selectbox("Activité", uniq_act, format_func=lambda x: f"{x} - {activity_labels_fr.get(x)}", key="sel_act")
            idxs = np.where((subjects == sel_subj) & (labels == sel_act))[0]
            st.write(f"Séquences trouvées : {len(idxs)}")
            if len(idxs) == 0:
                st.warning("Aucune séquence pour ce Sujet+Activité.")
            else:
                sel_idx = st.select_slider("Index Séquence", options=list(idxs), value=int(idxs[0]), key="sel_idx")
                t = np.arange(128)
                fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
                colors_xyz = ['#ef4444', '#22c55e', '#3b82f6']
                axes[0].plot(t, body_acc_x[sel_idx], color=colors_xyz[0], label="X")
                axes[0].plot(t, body_acc_y[sel_idx], color=colors_xyz[1], label="Y")
                axes[0].plot(t, body_acc_z[sel_idx], color=colors_xyz[2], label="Z")
                axes[0].set_title("Accéléromètre")
                axes[0].grid(True, color='#333', alpha=0.5)
                axes[0].legend(frameon=False)
                axes[1].plot(t, body_gyro_x[sel_idx], color=colors_xyz[0], label="X")
                axes[1].plot(t, body_gyro_y[sel_idx], color=colors_xyz[1], label="Y")
                axes[1].plot(t, body_gyro_z[sel_idx], color=colors_xyz[2], label="Z")
                axes[1].set_title("Gyroscope")
                axes[1].grid(True, color='#333', alpha=0.5)
                axes[1].legend(frameon=False)
                st.pyplot(fig)
                df_export = pd.DataFrame({
                    "t": t,
                    "acc_x": body_acc_x[sel_idx],
                    "acc_y": body_acc_y[sel_idx],
                    "acc_z": body_acc_z[sel_idx],
                    "gyro_x": body_gyro_x[sel_idx],
                    "gyro_y": body_gyro_y[sel_idx],
                    "gyro_z": body_gyro_z[sel_idx]
                })
                st.download_button("Télécharger CSV", data=df_export.to_csv(index=False).encode("utf-8"),
                                   file_name=f"signal_subj{sel_subj}_act{sel_act}_idx{sel_idx}.csv",
                                   mime="text/csv")

# -------------------------
# PAGE: Entraîner modèles (exécution script)
# -------------------------
elif page == "Entraîner modèles":
    st.title("Entraînement des Modèles")
    st.write("Lancer l'entraînement via le script src/evaluate.py (ou src/train_models.py).")
    if st.button("Lancer l'entraînement (peut prendre plusieurs minutes)", key="train_button"):
        with st.spinner("Entraînement en cours ..."):
            succ, out = run_training_script()
            if succ:
                st.success("Entraînement terminé — modèles et outputs mis à jour.")
                with st.expander("Voir logs (extrait)"):
                    st.code(out[:5000])
                models.clear()
                models.update(load_models())
                scaler = load_scaler()
                metrics_df = load_model_comparison()
            else:
                st.error("Erreur pendant l'entraînement.")
                st.code(out)

# -------------------------
# PAGE: Prédiction Live
# -------------------------
elif page == "Prédiction Live":
    st.title("Prédiction Live")
    col_left, col_right = st.columns([2, 1])

    # RIGHT COLUMN : Modèles + Mapping (affiché uniquement une fois via variable 'models')
    with col_right:
        st.markdown("**Modèles actifs :**")
        if len(models) == 0:
            st.write("- Aucun modèle chargé")
        else:
            for name in models.keys():
                st.write(f"- {name}")
        st.markdown("---")
        st.markdown("**Activités (ID → FR)**")
        mapping_df = pd.DataFrame([[k, activity_labels_fr[k]] for k in activity_labels.keys()], columns=["ID", "Activité"])
        st.dataframe(mapping_df, hide_index=True)

    # LEFT COLUMN : Upload / saisie
    with col_left:
        upload_mode = st.radio("Source :", ("Saisie Manuelle / CSV", "Fichier Test Complet"), key="upload_mode_main")

        # Mode 1 : saisie manuelle ou CSV small
        if upload_mode == "Saisie Manuelle / CSV":
            text_input = st.text_area("Coller 561 valeurs (séparées par virgule) ou uploader un CSV (1 ligne)", height=140, key="manual_text")
            uploaded = st.file_uploader("Ou uploader un fichier CSV (1 ligne)", type=["csv"], key="upload_single")

            df_input = None
            if uploaded is not None:
                try:
                    df_input = pd.read_csv(uploaded, header=None)
                except Exception as e:
                    st.error(f"Lecture du CSV échouée : {e}")
            elif text_input and text_input.strip():
                try:
                    vals = [float(x) for x in text_input.strip().split(",")]
                    df_input = pd.DataFrame([vals])
                except Exception:
                    st.error("Impossible d'interpréter la ligne. Vérifiez le format (virgules, 561 valeurs).")

            if df_input is not None:
                st.markdown("**Aperçu des données**")
                st.dataframe(df_input.head())
                if df_input.shape[1] != 561:
                    st.error(f"Le fichier doit contenir 561 colonnes (features). Trouvé : {df_input.shape[1]}")
                elif len(models) == 0:
                    st.error("Aucun modèle disponible. Entraînez les modèles d'abord (onglet 'Entraîner modèles').")
                else:
                    if st.button("Prédire (ligne)", key="predict_single"):
                        try:
                            res = predict_dataframe(models, scaler, df_input)
                            df_res = preds_to_df(res, activity_labels_fr)  # labels FR pour affichage
                            st.markdown("**Résultats**")
                            st.dataframe(df_res)
                            csv_bytes = df_res.to_csv(index=False).encode("utf-8")
                            st.download_button("Télécharger résultats (CSV)", data=csv_bytes, file_name="predictions_single_row.csv", mime="text/csv")
                        except Exception as e:
                            st.error(f"Erreur pendant la prédiction : {e}")

        # Mode 2 : fichier X_test complet (upload ou utiliser X_test local détecté)
        else:
            uploaded_full = st.file_uploader("Uploader X_test.txt (ou CSV)", type=["txt", "csv"], key="upload_full")
            # suggestion d'utiliser X_test local si présent
            candidate = None
            if base_data:
                possible = os.path.join(base_data, "test", "X_test.txt")
                if os.path.exists(possible):
                    candidate = possible
                    st.info(f"Fichier X_test détecté localement : {possible}")
            # bouton pour utiliser la copie locale
            use_local = False
            if uploaded_full is None and candidate:
                if st.button("Utiliser le X_test local détecté", key="use_local_x_test"):
                    use_local = True

            dfX = None
            try:
                if use_local:
                    dfX = read_X_file(candidate)
                elif uploaded_full is not None:
                    # read uploaded file-like
                    try:
                        dfX = read_X_file(uploaded_full)
                    except Exception:
                        uploaded_full.seek(0)
                        dfX = pd.read_csv(uploaded_full, header=None)
            except Exception as e:
                st.error(f"Erreur lecture X_test : {e}")
                dfX = None

            if dfX is not None:
                st.markdown("**Aperçu X_test**")
                st.write(f"Shape: {dfX.shape}")
                st.dataframe(dfX.head(5))
                if dfX.shape[1] != 561:
                    st.error("Le fichier X_test a un nombre de colonnes différent de 561.")
                elif len(models) == 0:
                    st.error("Aucun modèle disponible pour prédiction.")
                else:
                    if st.button("Prédire X_test (toutes les lignes)", key="predict_full"):
                        with st.spinner("Prédiction en cours ..."):
                            try:
                                res = predict_dataframe(models, scaler, dfX)
                                df_res = preds_to_df(res, activity_labels_fr)
                                st.markdown("**Résultats (aperçu 10 lignes)**")
                                st.dataframe(df_res.head(10))
                                csv_bytes = df_res.to_csv(index=False).encode("utf-8")
                                st.download_button("Télécharger résultats X_test (CSV)", data=csv_bytes, file_name="predictions_X_test.csv", mime="text/csv")
                            except Exception as e:
                                st.error(f"Erreur pendant la prédiction X_test : {e}")

# -------------------------
# PAGE: Aide / Documentation
# -------------------------
elif page == "Aide / Documentation":
    st.title("Aide & Documentation")
    st.markdown("""
    **Guide rapide :**
    - Utilisez 'Entraîner modèles' pour (re)créer les modèles et outputs (prend du temps).
    - 'Comparer modèles' affiche les métriques enregistrées dans outputs/model_comparison.csv.
    - 'Explorer signaux' permet de visualiser les fenêtres 128-points (accéléromètre/gyro).
    - 'Prédiction Live' accepte soit une **ligne unique** (561 features), soit le fichier **X_test** complet.
    """)
    st.markdown("**Notes techniques :**")
    st.write("- Les modèles doivent supporter `.predict()` ; `.predict_proba()` est utilisée si disponible.")
    st.write("- Le `scaler.pkl` est appliqué avant la prédiction (si présent).")
    st.write("- Si vous avez des erreurs, collez le traceback ici et je vous aide à corriger.")
