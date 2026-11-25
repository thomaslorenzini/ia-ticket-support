"""Application Streamlit : tri automatique de tickets de support.

Lancement, depuis la racine du dépôt :
    streamlit run app.py

Deux modes :
- démo (sans clé) : on choisit un ticket de validation déjà passé par le LLM (fichiers data/*.csv) ;
- nouveau ticket (clé dans .env) : le LLM remplit la fiche et choisit un service en direct.

Le classifieur est entraîné EN DEHORS de l'application, puis chargé depuis models/ (joblib).
"""

import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.llm import MODELE, FicheTicket, appeler, creer_client  # noqa: E402

DONNEES = RACINE / "data"
CHEMIN_MODELE = RACINE / "models" / "classifieur.joblib"
CHAMPS_FICHE = list(FicheTicket.model_fields)

st.set_page_config(page_title="Tri de tickets de support", layout="wide")


@st.cache_data
def charger_demo() -> pd.DataFrame:
    """Tickets de validation avec leur fiche (approche A) et le service choisi par le LLM (approche B)."""
    tickets = pd.read_csv(DONNEES / "echantillon.csv")
    fiches = pd.read_csv(DONNEES / "fiches_v1_valid.csv")[["id_source", *CHAMPS_FICHE]]
    services = pd.read_csv(DONNEES / "service_llm_valid.csv")[["id_source", "service"]]
    return (tickets[tickets["split"] == "valid"]
            .merge(fiches, on="id_source")
            .merge(services.rename(columns={"service": "service_llm"}), on="id_source"))


@st.cache_resource
def charger_modele():
    """Classifieur entraîné hors de l'application ; None tant qu'il n'existe pas."""
    return joblib.load(CHEMIN_MODELE) if CHEMIN_MODELE.exists() else None


def afficher_resultats(fiche: dict, service_llm: str | None, vrai_service: str | None = None):
    modele = charger_modele()
    # types numpy (venant de pandas) -> types Python, pour st.json et le modèle
    fiche = {k: (fiche[k].item() if hasattr(fiche[k], "item") else fiche[k]) for k in CHAMPS_FICHE}
    col_fiche, col_clf, col_llm = st.columns(3)

    with col_fiche:
        st.subheader("1. Fiche produite par le LLM")
        st.caption("Sortie structurée (IA générative)")
        st.json({k: fiche[k] for k in CHAMPS_FICHE})

    with col_clf:
        st.subheader("2. Approche A : classifieur")
        st.caption("Fiche → modèle entraîné (IA prédictive)")
        if modele is None:
            st.info(f"Pas encore de modèle entraîné ({CHEMIN_MODELE.relative_to(RACINE)}).")
        else:
            X = pd.DataFrame([{k: fiche[k] for k in CHAMPS_FICHE}])
            probas = pd.Series(modele.predict_proba(X)[0], index=modele.classes_).sort_values()
            st.metric("Service prédit", probas.index[-1], f"{probas.iloc[-1]:.0%}")
            st.bar_chart(probas, horizontal=True)

    with col_llm:
        st.subheader("3. Approche B : LLM seul")
        st.caption("Le LLM choisit directement le service")
        st.metric("Service choisi", service_llm or "—")

    if vrai_service:
        st.success(f"Service réel (étiquette du jeu de données) : **{vrai_service}**")


st.title("Tri automatique de tickets de support")
st.caption(f"LLM : `{MODELE}` · Classification × sorties structurées")

onglet_demo, onglet_nouveau = st.tabs(["Démo (tickets déjà extraits)", "Nouveau ticket (clé requise)"])

with onglet_demo:
    demo = charger_demo()
    choix = st.selectbox(
        "Ticket de validation", demo.index,
        format_func=lambda i: f"#{demo.at[i, 'id_source']} — {demo.at[i, 'subject'] if pd.notna(demo.at[i, 'subject']) else '(sans sujet)'}")
    ligne = demo.loc[choix]
    with st.expander("Texte du ticket", expanded=True):
        st.markdown(f"**{ligne['subject'] if pd.notna(ligne['subject']) else '(sans sujet)'}**")
        st.text(str(ligne["body"]).replace("\\n", "\n"))
    afficher_resultats(ligne.to_dict(), ligne["service_llm"], ligne["queue"])

with onglet_nouveau:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        st.warning("Renseignez ANTHROPIC_API_KEY dans le fichier .env pour analyser un nouveau ticket.")
    else:
        with st.form("nouveau_ticket"):
            sujet = st.text_input("Sujet")
            corps = st.text_area("Description", height=200)
            envoye = st.form_submit_button("Analyser")
        if envoye and corps.strip():
            with st.spinner("Appel du LLM…"):
                client = creer_client()
                fiche = appeler(client, "fiche", sujet, corps)
                service = appeler(client, "service", sujet, corps)
            if fiche["erreur"]:
                st.error(fiche["erreur"])
            else:
                afficher_resultats(fiche, service.get("service"))
                st.caption(f"Coût des deux appels : {fiche['cout'] + service.get('cout', 0):.5f} $")
