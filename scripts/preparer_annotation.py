"""Prépare les fichiers d'annotation à la main (expérience sur la partie générative).

Lancement, depuis la racine du dépôt :
    .venv/bin/python scripts/preparer_annotation.py

Tire N_TICKETS tickets de VALID (graine fixe) et écrit un fichier Excel PAR ANNOTATEUR,
avec les MÊMES tickets dans le même ordre, en deux lots :
- lot 1 (tickets 1 à LOT_1, en jaune) : à annoter par les deux ;
- lot 2 (la suite, en bleu) : facultatif, seulement s'il reste du temps.
  La mesure n'utilise que les tickets remplis par les deux annotateurs : on peut s'arrêter à 30
  ou continuer jusqu'à 60 sans rien régénérer ;
- une ligne par ticket, une colonne par champ de la fiche, avec une liste déroulante
  qui n'accepte que les valeurs permises par le schéma (pas de faute de frappe possible) ;
- un onglet « consigne » avec la définition de chaque champ.

Ce qui n'est PAS dans les fichiers, volontairement :
- la fiche produite par le LLM (sinon on recopie au lieu de juger : biais d'ancrage) ;
- le service réel (il pourrait influencer le choix de type_probleme ou de produit).

Le script refuse d'écraser un fichier existant : une annotation commencée ne doit pas être perdue.
"""

import sys
from pathlib import Path
from typing import get_args

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.features import CHAMPS_FICHE, DONNEES, texte_ticket  # noqa: E402
from ia_ticket_support.llm import FicheTicket  # noqa: E402

N_TICKETS = 60
LOT_1 = 30          # le minimum à annoter ; le reste est facultatif
GRAINE = 42
ANNOTATEURS = ["thomas", "liam"]
DOSSIER = DONNEES / "annotations"

# Règles données au LLM dans son prompt (SYSTEME_EXTRACTION) : les annotateurs jugent avec les mêmes.
REGLES = [
    "Ne te fonde que sur ce qui est écrit dans le ticket. N'invente rien.",
    "Si une information n'apparaît pas, choisis la valeur prévue pour ce cas (none_or_unclear, other) ou false.",
    "Pour l'urgence, rapporte celle que le client exprime (urgent, ASAP, critical…), pas ton propre jugement.",
    f"Commence par les tickets 1 à {LOT_1} (en jaune) : c'est le minimum. Les suivants (en bleu) sont facultatifs.",
    "Annote seul, sans en parler à l'autre annotateur avant d'avoir fini : on mesure votre accord.",
    "Utilise la colonne « commentaire » si tu hésites vraiment entre deux valeurs (note lesquelles).",
]


def valeurs_permises(champ: str) -> list[str]:
    """Les valeurs du Literal (ou true / false pour un booléen), telles que le LLM devait les choisir."""
    annotation = FicheTicket.model_fields[champ].annotation
    return ["true", "false"] if annotation is bool else list(get_args(annotation))


def definition(champ: str) -> str:
    return (FicheTicket.model_fields[champ].description
            or "(pas de définition dans le schéma : le LLM n'en avait pas non plus, seulement le nom du champ)")


def tirer_tickets() -> pd.DataFrame:
    echantillon = pd.read_csv(DONNEES / "echantillon.csv")
    valid = echantillon[echantillon["split"] == "valid"]
    tirage = valid.sample(n=N_TICKETS, random_state=GRAINE).reset_index(drop=True)
    tirage["texte"] = [texte_ticket(None, c) for c in tirage["body"]]
    tirage["subject"] = tirage["subject"].fillna("(sans sujet)")
    return tirage


def ecrire_classeur(tickets: pd.DataFrame, chemin: Path, annotateur: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "annotation"
    entetes = ["n", "id_source", "sujet", "texte", *CHAMPS_FICHE, "commentaire"]
    ws.append(entetes)
    for i, t in tickets.iterrows():
        ws.append([i + 1, int(t["id_source"]), t["subject"], t["texte"], *[None] * len(CHAMPS_FICHE), None])

    # Mise en forme : en-tête figé, texte lisible, colonnes à remplir en jaune
    gras = Font(bold=True)
    jaune, bleu = PatternFill("solid", fgColor="FFF4CC"), PatternFill("solid", fgColor="DCEBFA")
    for cellule in ws[1]:
        cellule.font = gras
    ws.freeze_panes = "E2"
    largeurs = {"A": 4, "B": 9, "C": 30, "D": 80}
    for col, largeur in largeurs.items():
        ws.column_dimensions[col].width = largeur
    derniere = len(tickets) + 1
    for ligne in ws.iter_rows(min_row=2, max_row=derniere):
        for cellule in ligne[:4]:
            cellule.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions[ws.cell(1, len(entetes)).column_letter].width = 40

    # Une liste déroulante par champ : seules les valeurs du schéma sont acceptées.
    # Les listes sont dans un onglet caché : Excel limite une liste écrite en ligne à 255 caractères,
    # et celle de type_probleme les dépasse.
    listes = wb.create_sheet("listes")
    listes.sheet_state = "hidden"
    for j, champ in enumerate(CHAMPS_FICHE, start=5):
        lettre = ws.cell(1, j).column_letter
        ws.column_dimensions[lettre].width = 24
        valeurs = valeurs_permises(champ)
        col_liste = listes.cell(1, j - 4).column_letter
        for k, valeur in enumerate(valeurs, start=1):
            listes[f"{col_liste}{k}"] = valeur
        validation = DataValidation(type="list", formula1=f"listes!${col_liste}$1:${col_liste}${len(valeurs)}",
                                    allow_blank=True, showErrorMessage=True,
                                    errorTitle="Valeur non permise",
                                    error="Choisis une valeur dans la liste déroulante.")
        ws.add_data_validation(validation)
        validation.add(f"{lettre}2:{lettre}{derniere}")
        for ligne in range(2, derniere + 1):
            ws.cell(ligne, j).fill = jaune if ligne - 1 <= LOT_1 else bleu

    # Onglet consigne
    consigne = wb.create_sheet("consigne")
    consigne.append([f"Annotateur : {annotateur}"])
    consigne.append([f"{N_TICKETS} tickets de valid, tirés avec la graine {GRAINE}. Remplir les cases avec la liste déroulante : "
                     f"d'abord les tickets 1 à {LOT_1} (jaune, obligatoires), puis les suivants (bleu) s'il reste du temps."])
    consigne.append([])
    consigne.append(["Règles (les mêmes que celles données au LLM)"])
    for regle in REGLES:
        consigne.append(["• " + regle])
    consigne.append([])
    consigne.append(["champ", "définition", "valeurs permises"])
    for champ in CHAMPS_FICHE:
        consigne.append([champ, definition(champ), ", ".join(valeurs_permises(champ))])
    for ligne in consigne.iter_rows():
        for cellule in ligne:
            cellule.alignment = Alignment(wrap_text=True, vertical="top")
    for ligne in (1, 4, 4 + len(REGLES) + 2):
        consigne.cell(ligne, 1).font = gras
    consigne.column_dimensions["A"].width = 22
    consigne.column_dimensions["B"].width = 80
    consigne.column_dimensions["C"].width = 60

    wb.save(chemin)


def main() -> None:
    DOSSIER.mkdir(exist_ok=True)
    tickets = tirer_tickets()
    for annotateur in ANNOTATEURS:
        chemin = DOSSIER / f"annotation_{annotateur}.xlsx"
        if chemin.exists():
            print(f"existe déjà, non écrasé : {chemin.relative_to(RACINE)}")
            continue
        ecrire_classeur(tickets, chemin, annotateur)
        print(f"écrit : {chemin.relative_to(RACINE)}")
    tickets[["id_source"]].to_csv(DOSSIER / "tickets_annotes.csv", index=False)
    for nom, lot in [("lot 1", tickets.iloc[:LOT_1]), ("lots 1 + 2", tickets)]:
        print(f"{nom} : {len(lot)} tickets, {lot['queue'].nunique()} services sur 10")


if __name__ == "__main__":
    main()
