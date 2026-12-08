import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Financial Anomaly Detection", page_icon="🔎", layout="wide")

st.title("🔎 Financial Anomaly Detection")
st.caption("Application de détection des transactions financières atypiques par intelligence artificielle")

with st.sidebar:
    st.header("Paramètres")
    contamination = st.slider(
        "Proportion estimée d'anomalies",
        min_value=0.01, max_value=0.20, value=0.05, step=0.01,
        help="C'est une estimation utilisée par le modèle, pas un taux réel connu à l'avance."
    )
    st.info("Le modèle utilisé dans cette première version est Isolation Forest.")

st.subheader("1. Importer les données")
uploaded_file = st.file_uploader("Choisissez un fichier CSV", type=["csv"])

if uploaded_file is None:
    st.info("Importez un fichier CSV contenant vos transactions pour commencer.")
    st.markdown("""
    **Format conseillé :**
    - Une ligne par transaction.
    - Des colonnes numériques telles que montant, solde, frais ou quantité.
    - Vous pouvez aussi conserver des colonnes descriptives (date, référence, catégorie).
    """)
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Impossible de lire le fichier CSV : {exc}")
    st.stop()

if df.empty:
    st.error("Le fichier est vide.")
    st.stop()

st.success(f"Fichier chargé : {len(df):,} lignes et {len(df.columns)} colonnes.")
with st.expander("Aperçu des données", expanded=True):
    st.dataframe(df.head(10), use_container_width=True)

st.subheader("2. Choisir les variables d'analyse")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if not numeric_cols:
    st.error("Aucune colonne numérique n'a été détectée. Le modèle a besoin de variables numériques.")
    st.stop()

selected_cols = st.multiselect(
    "Sélectionnez les colonnes numériques à analyser",
    options=numeric_cols,
    default=numeric_cols
)

if not selected_cols:
    st.warning("Sélectionnez au moins une colonne numérique.")
    st.stop()

X = df[selected_cols].replace([np.inf, -np.inf], np.nan)
valid_mask = X.notna().all(axis=1)
X_valid = X.loc[valid_mask]

if len(X_valid) < 5:
    st.error("Il faut au moins 5 lignes complètes pour effectuer une détection.")
    st.stop()

if X_valid.nunique(dropna=False).max() <= 1 and all(X_valid[c].nunique() <= 1 for c in selected_cols):
    st.error("Les variables sélectionnées ne varient pas. Choisissez d'autres colonnes.")
    st.stop()

st.caption(f"{len(X_valid):,} lignes seront analysées. Les lignes avec valeurs manquantes dans les variables choisies seront signalées comme non analysées.")

if st.button("🚀 Lancer la détection des anomalies", type="primary", use_container_width=True):
    with st.spinner("Analyse des transactions en cours..."):
        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=42
        )
        predictions = model.fit_predict(X_valid)
        scores = model.decision_function(X_valid)

        result = df.copy()
        result["Statut_detection"] = "Non analysée"
        result["Score_anomalie"] = np.nan
        result.loc[X_valid.index, "Statut_detection"] = np.where(
            predictions == -1, "Anomalie", "Normale"
        )
        result.loc[X_valid.index, "Score_anomalie"] = scores
        result["Statut_detection"] = result["Statut_detection"].astype(str)

        anomalies = result[result["Statut_detection"] == "Anomalie"]
        normal = result[result["Statut_detection"] == "Normale"]
        analyzed_count = len(X_valid)
        anomaly_count = len(anomalies)
        normal_count = len(normal)
        anomaly_rate = anomaly_count / analyzed_count * 100

    st.session_state["result"] = result
    st.session_state["selected_cols"] = selected_cols
    st.session_state["metrics"] = (analyzed_count, anomaly_count, normal_count, anomaly_rate)

if "result" in st.session_state:
    result = st.session_state["result"]
    selected_cols = st.session_state["selected_cols"]
    analyzed_count, anomaly_count, normal_count, anomaly_rate = st.session_state["metrics"]

    st.subheader("3. Résultats de la détection")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions analysées", f"{analyzed_count:,}")
    c2.metric("Anomalies détectées", f"{anomaly_count:,}")
    c3.metric("Transactions normales", f"{normal_count:,}")
    c4.metric("Part des anomalies", f"{anomaly_rate:.2f}%")

    st.warning("Une anomalie est une transaction statistiquement atypique selon le modèle. Cela ne prouve pas une fraude : chaque cas doit être vérifié.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Répartition des résultats**")
        fig, ax = plt.subplots()
        ax.bar(["Normales", "Anomalies"], [normal_count, anomaly_count])
        ax.set_ylabel("Nombre de transactions")
        ax.set_title("Transactions détectées")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Distribution des scores**")
        fig, ax = plt.subplots()
        scores = result["Score_anomalie"].dropna()
        ax.hist(scores, bins=25)
        ax.set_xlabel("Score de décision")
        ax.set_ylabel("Fréquence")
        ax.set_title("Distribution des scores du modèle")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("4. Transactions détectées comme anomalies")
    st.dataframe(
        result[result["Statut_detection"] == "Anomalie"].sort_values("Score_anomalie"),
        use_container_width=True
    )

    st.subheader("5. Télécharger les résultats")
    csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Télécharger les résultats en CSV",
        data=csv_bytes,
        file_name="resultats_detection_anomalies.csv",
        mime="text/csv",
        use_container_width=True
    )
    st.caption("Le fichier téléchargé contient les données initiales, le statut de détection et le score d'anomalie.")
else:
    st.info("Après avoir choisi les colonnes, cliquez sur « Lancer la détection des anomalies ».")
