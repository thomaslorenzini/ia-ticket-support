"""Application Streamlit : tri automatique de tickets de support.

Lancement, depuis la racine du dépôt :
    streamlit run app.py

Deux modes :
- démo (sans clé) : on choisit un ticket de validation déjà passé par le LLM (fichiers data/*.csv) ;
- nouveau ticket (clé dans .env) : le LLM remplit la fiche et choisit un service en direct.

Les classifieurs sont entraînés EN DEHORS de l'application (scripts/entrainer_classifieur.py),
puis chargés une fois depuis models/ (joblib).
"""

import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.features import (  # noqa: E402
    CHAMPS_FICHE, COLONNE_TEXTE, DONNEES, MODELES, charger_split, fiche_vers_X, texte_ticket)
from ia_ticket_support.llm import MODELE, appeler, creer_client  # noqa: E402

st.set_page_config(page_title="Tri de tickets de support", layout="wide")


@st.cache_data
def charger_demo() -> pd.DataFrame:
    """Tickets de validation avec leur fiche (approche A) et le service choisi par le LLM (approche B)."""
    services = pd.read_csv(DONNEES / "service_llm_valid.csv")[["id_source", "service"]]
    return charger_split("valid").merge(services.rename(columns={"service": "service_llm"}), on="id_source")


@st.cache_resource
def charger_modele(nom: str):
    """Modèle entraîné hors de l'application ; None tant qu'il n'existe pas."""
    chemin = MODELES / f"{nom}.joblib"
    return joblib.load(chemin) if chemin.exists() else None


def afficher_probas(modele, X: pd.DataFrame, nom_fichier: str):
    if modele is None:
        st.info(f"Pas encore de modèle entraîné (models/{nom_fichier}.joblib).")
        return
    probas = pd.Series(modele.predict_proba(X)[0], index=modele.classes_).sort_values()
    st.metric("Service prédit", probas.index[-1], f"probabilité {probas.iloc[-1]:.0%}", delta_color="off")
    st.bar_chart(probas, horizontal=True, height=320)


def afficher_resultats(fiche: dict, texte: str, service_llm: str | None, vrai_service: str | None = None):
    # types numpy (venant de pandas) -> types Python, pour st.json et le modèle
    fiche = {k: (fiche[k].item() if hasattr(fiche[k], "item") else fiche[k]) for k in CHAMPS_FICHE}

    col_fiche, col_a, col_b, col_c = st.columns([1, 1.3, 0.8, 1.3])
    with col_fiche:
        st.subheader("Fiche du LLM")
        st.caption("Sortie structurée (IA générative)")
        st.json(fiche)
    with col_a:
        st.subheader("A · fiche → classifieur")
        st.caption("Régression logistique sur la fiche (IA prédictive)")
        afficher_probas(charger_modele("classifieur"), fiche_vers_X(fiche), "classifieur")
    with col_b:
        st.subheader("B · LLM seul")
        st.caption("Le LLM choisit directement le service")
        st.metric("Service choisi", service_llm or "—")
    with col_c:
        st.subheader("C · texte → TF-IDF")
        st.caption("Référence sans LLM : régression logistique sur le texte")
        afficher_probas(charger_modele("tfidf"), pd.DataFrame({COLONNE_TEXTE: [texte]}), "tfidf")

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
        st.text(ligne[COLONNE_TEXTE])
    afficher_resultats(ligne.to_dict(), ligne[COLONNE_TEXTE], ligne["service_llm"], ligne["queue"])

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
                afficher_resultats(fiche, texte_ticket(sujet, corps), service.get("service"))
                st.caption(f"Coût des deux appels : {fiche['cout'] + service.get('cout', 0):.5f} $")
