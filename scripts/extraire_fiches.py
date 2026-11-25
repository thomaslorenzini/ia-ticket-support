"""Exécute une tâche LLM sur une partie de l'échantillon et enregistre les résultats (cache).

Tâches (définies dans src/ia_ticket_support/llm.py) :
- fiche         : fiche structurée, zero-shot (approche A)        -> data/fiches_v1_<split>.csv
- fiche_fewshot : fiche structurée, avec 3 exemples (expérience)   -> data/fiches_v1_fewshot_<split>.csv
- service       : le LLM choisit seul le service (approche B)      -> data/service_llm_<split>.csv

Exemples, depuis la racine du dépôt :
    .venv/bin/python scripts/extraire_fiches.py --tache fiche --split train
    .venv/bin/python scripts/extraire_fiches.py --tache service --split test
    .venv/bin/python scripts/extraire_fiches.py --tache fiche --split valid --n 50 --suffixe stabilite

Reprise automatique : les tickets déjà présents dans le fichier de sortie sont sautés,
on peut donc relancer après une interruption sans repayer ce qui est fait.
"""

import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.llm import MODELE, TACHES, VERSION_SCHEMA, appeler_lot  # noqa: E402

META = ["id_source", "erreur", "stop_reason", "tokens_entree", "tokens_sortie", "cout"]


def fichier_sortie(tache: str, split: str, suffixe: str | None) -> Path:
    nom = {"fiche": f"fiches_{VERSION_SCHEMA}",
           "fiche_fewshot": f"fiches_{VERSION_SCHEMA}_fewshot",
           "service": "service_llm"}[tache]
    nom += f"_{split}" + (f"_{suffixe}" if suffixe else "")
    return RACINE / "data" / f"{nom}.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tache", choices=list(TACHES), required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], required=True)
    parser.add_argument("--n", type=int, default=None, help="les n premiers tickets (défaut : tous)")
    parser.add_argument("--suffixe", default=None, help="pour une seconde passe (ex. stabilite)")
    parser.add_argument("--paralleles", type=int, default=25)
    args = parser.parse_args()

    sortie = fichier_sortie(args.tache, args.split, args.suffixe)
    ech = pd.read_csv(RACINE / "data/echantillon.csv")
    ech = ech[ech["split"] == args.split]
    if args.n:
        ech = ech.head(args.n)

    deja = set(pd.read_csv(sortie)["id_source"]) if sortie.exists() else set()
    a_faire = ech[~ech["id_source"].isin(deja)]
    print(f"{MODELE} | {args.tache} | {args.split} : {len(a_faire)} à faire "
          f"({len(deja)} déjà faits) -> {sortie.relative_to(RACINE)}", flush=True)
    if a_faire.empty:
        return

    schema = TACHES[args.tache][0]
    colonnes = META + list(schema.model_fields)
    verrou = threading.Lock()
    compteur = {"n": 0}
    debut = time.perf_counter()

    with open(sortie, "a", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.DictWriter(fichier, fieldnames=colonnes, extrasaction="ignore")
        if not deja:
            ecrivain.writeheader()

        def sauver(resultat: dict) -> None:
            with verrou:
                ecrivain.writerow(resultat)
                fichier.flush()
                compteur["n"] += 1
                if compteur["n"] % 100 == 0:
                    print(f"  {compteur['n']}/{len(a_faire)} "
                          f"({time.perf_counter() - debut:.0f} s)", flush=True)

        tickets = list(zip(a_faire["id_source"], a_faire["subject"], a_faire["body"]))
        resultats = appeler_lot(tickets, args.tache, n_paralleles=args.paralleles, rappel=sauver)

    duree = time.perf_counter() - debut
    erreurs = sum(1 for r in resultats if r.get("erreur"))
    cout = sum(r.get("cout", 0) or 0 for r in resultats)
    print(f"Terminé : {len(resultats)} tickets en {duree:.0f} s, {erreurs} erreur(s), "
          f"coût {cout:.4f} $", flush=True)


if __name__ == "__main__":
    main()
