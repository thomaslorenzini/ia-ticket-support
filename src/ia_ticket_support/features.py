"""Préparation des données pour les classifieurs : la même dans les scripts et dans l'application.

- Approche A : X = les champs de la fiche produite par le LLM (catégories et booléens).
- Approche C : X = le texte brut du ticket (sujet + corps).
- Cible : le service (`queue`) de l'échantillon.

Les fiches sont jointes à l'échantillon par `id_source`.
"""

from pathlib import Path

import pandas as pd

from ia_ticket_support.llm import VERSION_SCHEMA, FicheTicket

RACINE = Path(__file__).resolve().parents[2]
DONNEES = RACINE / "data"
MODELES = RACINE / "models"

CHAMPS_FICHE = list(FicheTicket.model_fields)   # colonnes de l'approche A
COLONNE_TEXTE = "texte"                          # colonne de l'approche C
CIBLE = "queue"


def texte_ticket(sujet, corps) -> str:
    """Sujet + corps, en gérant les sujets absents (16 % des tickets) et les \\n littéraux du CSV."""
    sujet = "" if sujet is None or sujet != sujet else str(sujet)   # x != x : NaN de pandas
    corps = "" if corps is None or corps != corps else str(corps)
    return f"{sujet}\n{corps}".replace("\\n", "\n").strip()


def charger_split(split: str, version: str = VERSION_SCHEMA) -> pd.DataFrame:
    """Tickets d'un split avec leur fiche, leur texte et leur service.

    Lève une erreur si une fiche manque ou contient une erreur d'extraction :
    on ne veut pas évaluer en silence sur un sous-ensemble.
    """
    tickets = pd.read_csv(DONNEES / "echantillon.csv")
    tickets = tickets[tickets["split"] == split]
    fiches = pd.read_csv(DONNEES / f"fiches_{version}_{split}.csv")
    if fiches["erreur"].notna().any():
        raise ValueError(f"{fiches['erreur'].notna().sum()} fiches en erreur dans {split}")
    df = tickets.merge(fiches[["id_source", *CHAMPS_FICHE]], on="id_source", how="inner")
    if len(df) != len(tickets):
        raise ValueError(f"{len(tickets) - len(df)} tickets de {split} sans fiche")
    df[COLONNE_TEXTE] = [texte_ticket(s, c) for s, c in zip(df["subject"], df["body"])]
    return df.reset_index(drop=True)


def fiche_vers_X(fiche: dict) -> pd.DataFrame:
    """Une fiche (dict renvoyé par le LLM) → la ligne attendue par le classifieur de l'approche A."""
    return pd.DataFrame([{champ: fiche[champ] for champ in CHAMPS_FICHE}])
