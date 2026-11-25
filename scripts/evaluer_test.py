"""Évaluation finale, UNE SEULE FOIS, sur le jeu TEST (400 tickets jamais utilisés jusqu'ici).

Lancement, depuis la racine du dépôt :
    .venv/bin/python scripts/evaluer_test.py

Les modèles sont ceux figés par scripts/entrainer_classifieur.py (réglés sur train, choisis sur
valid). Rien n'est réentraîné ni réglé ici : on mesure, c'est tout.

Approches : baseline (classe majoritaire de train), A (models/classifieur.joblib),
B (data/service_llm_test.csv, réponses du LLM en cache) et C (models/tfidf.joblib).

Sorties dans resultats/test/ :
- scores.csv                 : exactitude, F1 macro, F1 pondérée par approche ;
- par_service.csv            : précision, rappel et F1 de chaque service, par approche ;
- confusion_<approche>.csv / .png : matrices de confusion de A, B et C.

Garde-fou : le script refuse de tourner si resultats/test/scores.csv existe déjà.
Regarder le test, changer un modèle, puis réévaluer, c'est régler sur le test (TP3 §6.1).
Pour relancer quand même (par exemple après un simple changement d'affichage) : --forcer.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support)

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.features import (  # noqa: E402
    CHAMPS_FICHE, CIBLE, COLONNE_TEXTE, DONNEES, MODELES, charger_split)
from ia_ticket_support.llm import SERVICES  # noqa: E402

SORTIE = RACINE / "resultats" / "test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forcer", action="store_true", help="relancer malgré une évaluation existante")
    args = parser.parse_args()
    if (SORTIE / "scores.csv").exists() and not args.forcer:
        sys.exit(f"Évaluation déjà faite ({(SORTIE / 'scores.csv').relative_to(RACINE)}). "
                 "Le test ne sert qu'une fois : voir l'en-tête du script avant d'utiliser --forcer.")

    train, test = charger_split("train"), charger_split("test")
    y_test = test[CIBLE]

    service_llm = pd.read_csv(DONNEES / "service_llm_test.csv")
    if service_llm["erreur"].notna().any():
        raise ValueError("des réponses du LLM sont en erreur dans service_llm_test.csv")
    service_llm = service_llm.set_index("id_source")["service"]

    nom_A = (RACINE / "resultats" / "modele_final_A.txt").read_text().strip()
    predictions = {
        "baseline": DummyClassifier(strategy="most_frequent")
        .fit(train[CHAMPS_FICHE], train[CIBLE]).predict(test[CHAMPS_FICHE]),
        "A": joblib.load(MODELES / "classifieur.joblib").predict(test[CHAMPS_FICHE]),
        "B": test["id_source"].map(service_llm).to_numpy(),
        "C": joblib.load(MODELES / "tfidf.joblib").predict(test[[COLONNE_TEXTE]]),
    }
    if pd.isna(predictions["B"]).any():
        raise ValueError("des tickets de test n'ont pas de réponse du LLM")
    descriptions = {"baseline": "classe majoritaire", "A": f"LLM → {nom_A}", "B": "LLM seul (Haiku)",
                    "C": "TF-IDF + régression logistique"}

    SORTIE.mkdir(parents=True, exist_ok=True)
    scores, par_service = [], []
    for approche, y_pred in predictions.items():
        scores.append({"approche": approche, "modele": descriptions[approche],
                       "exactitude": accuracy_score(y_test, y_pred),
                       "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
                       "f1_ponderee": f1_score(y_test, y_pred, average="weighted", zero_division=0),
                       "date": date.today().isoformat()})
        p, r, f, n = precision_recall_fscore_support(y_test, y_pred, labels=SERVICES, zero_division=0)
        par_service += [{"approche": approche, "service": s, "precision": p[i], "rappel": r[i],
                         "f1": f[i], "tickets": n[i], "predits": int((y_pred == s).sum())}
                        for i, s in enumerate(SERVICES)]
        if approche == "baseline":
            continue
        matrice = confusion_matrix(y_test, y_pred, labels=SERVICES)
        pd.DataFrame(matrice, index=SERVICES, columns=SERVICES).to_csv(SORTIE / f"confusion_{approche}.csv")
        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay(matrice, display_labels=SERVICES).plot(
            ax=ax, cmap="Blues", colorbar=False, xticks_rotation=60)
        ax.set_title(f"Approche {approche} ({descriptions[approche]}) — test, {len(test)} tickets")
        ax.set_xlabel("service prédit")
        ax.set_ylabel("service réel")
        fig.tight_layout()
        fig.savefig(SORTIE / f"confusion_{approche}.png", dpi=120)
        plt.close(fig)

    scores = pd.DataFrame(scores)
    scores.to_csv(SORTIE / "scores.csv", index=False)
    pd.DataFrame(par_service).to_csv(SORTIE / "par_service.csv", index=False)
    print(f"TEST : {len(test)} tickets\n")
    print(scores.drop(columns="date").round(3).to_string(index=False))
    print(f"\nRésultats dans {SORTIE.relative_to(RACINE)}/")


if __name__ == "__main__":
    main()
