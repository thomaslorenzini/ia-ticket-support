"""Extrait les fiches d'une partie de l'échantillon et les enregistre (cache).

Exemples, depuis la racine du dépôt :
    .venv/bin/python scripts/extraire_fiches.py --split valid --n 200
    .venv/bin/python scripts/extraire_fiches.py --split train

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
sys.path.insert(0, str(RACINE))
from src.llm import MODELE, VERSION_SCHEMA, FicheTicket, extraire_lot  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "valid", "test"], required=True)
    parser.add_argument("--n", type=int, default=None, help="nombre de tickets (défaut : tous)")
    parser.add_argument("--paralleles", type=int, default=5)
    args = parser.parse_args()

    sortie = RACINE / f"data/fiches_{VERSION_SCHEMA}_{args.split}.csv"
    ech = pd.read_csv(RACINE / "data/echantillon.csv")
    ech = ech[ech["split"] == args.split]
    if args.n:
        ech = ech.head(args.n)

    deja = set(pd.read_csv(sortie)["id_source"]) if sortie.exists() else set()
    a_faire = ech[~ech["id_source"].isin(deja)]
    print(f"{MODELE} | schéma {VERSION_SCHEMA} | {args.split} : {len(a_faire)} à extraire "
          f"({len(deja)} déjà faits) -> {sortie.relative_to(RACINE)}")
    if a_faire.empty:
        return

    verrou = threading.Lock()
    compteur = {"n": 0}
    debut = time.perf_counter()
    fichier = open(sortie, "a", newline="", encoding="utf-8")
    ecrivain = None

    def sauver(resultat: dict) -> None:
        nonlocal ecrivain
        with verrou:
            if ecrivain is None:
                colonnes = ["id_source", "erreur", "stop_reason", "tokens_entree",
                            "tokens_sortie", "cout"] + list(FicheTicket.model_fields)
                ecrivain = csv.DictWriter(fichier, fieldnames=colonnes, extrasaction="ignore")
                if not deja:
                    ecrivain.writeheader()
            ecrivain.writerow(resultat)
            fichier.flush()
            compteur["n"] += 1
            if compteur["n"] % 25 == 0:
                print(f"  {compteur['n']}/{len(a_faire)} ({time.perf_counter() - debut:.0f} s)")

    tickets = list(zip(a_faire["id_source"], a_faire["subject"], a_faire["body"]))
    resultats = extraire_lot(tickets, n_paralleles=args.paralleles, rappel=sauver)
    fichier.close()

    duree = time.perf_counter() - debut
    erreurs = sum(1 for r in resultats if r.get("erreur"))
    cout = sum(r.get("cout", 0) or 0 for r in resultats)
    print(f"Terminé : {len(resultats)} tickets en {duree:.0f} s, {erreurs} erreur(s), coût {cout:.4f} $")


if __name__ == "__main__":
    main()
