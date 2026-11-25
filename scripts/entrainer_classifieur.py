"""Règle les classifieurs par validation croisée sur TRAIN, les compare sur VALID, les enregistre.

Lancement, depuis la racine du dépôt :
    .venv/bin/python scripts/entrainer_classifieur.py

Démarche (TP2 §6, TP3 §6) — test n'est JAMAIS utilisé ici :
1. Pour chaque modèle, les hyperparamètres sont choisis par validation croisée à 5 plis sur train
   (GridSearchCV, critère : F1 macro). L'échantillon ne garde qu'un ticket par famille de
   paraphrases : les plis ne partagent donc pas de quasi-copies.
2. Chaque modèle réglé est réentraîné sur tout train et mesuré sur valid.
3. Pour l'approche A, le modèle final est choisi sur valid (F1 macro). Si plusieurs sont à
   égalité (écart < EGALITE), on préfère le plus simple et le plus lisible : régression
   logistique, puis arbre, puis XGBoost.
4. Importance des champs du modèle A final, par permutation sur valid (TP3 §8).

Approches :
- baseline : la classe majoritaire (DummyClassifier) ;
- A        : fiche du LLM → OneHotEncoder → régression logistique, arbre ou XGBoost ;
- B        : le LLM choisit seul le service (déjà calculé : data/service_llm_valid.csv) ;
- C        : texte brut → TF-IDF → régression logistique.

Sorties :
- models/classifieur.joblib : approche A, modèle final (chargé par l'application) ;
- models/arbre.joblib       : approche A, arbre réglé (lisible, pour l'exposé) ;
- models/tfidf.joblib       : approche C ;
- resultats/reglage_cv.csv, resultats/valid.csv, resultats/importance_A.csv, resultats/arbre_A.txt.
"""

import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import export_text

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.features import (  # noqa: E402
    CHAMPS_FICHE, CIBLE, COLONNE_TEXTE, DONNEES, MODELES, charger_split)
from ia_ticket_support.modeles import (  # noqa: E402
    GRAINE, modele_A_arbre, modele_A_lr, modele_A_xgboost, modele_C)

RESULTATS = RACINE / "resultats"
EGALITE = 0.02   # écart de F1 macro en dessous duquel deux modèles sont jugés équivalents

# (approche, nom, constructeur, grille d'hyperparamètres, colonnes d'entrée)
CANDIDATS = [
    ("A", "fiche + régression logistique", modele_A_lr,
     {"modele__C": [0.01, 0.1, 1, 10, 100], "modele__class_weight": [None, "balanced"]}, CHAMPS_FICHE),
    ("A", "fiche + arbre", modele_A_arbre,
     {"modele__max_depth": [2, 3, 4, 6, 8, 12, None], "modele__min_samples_leaf": [1, 5, 10],
      "modele__class_weight": [None, "balanced"]}, CHAMPS_FICHE),
    ("A", "fiche + XGBoost", modele_A_xgboost,
     {"modele__n_estimators": [100, 300], "modele__max_depth": [2, 4, 6],
      "modele__learning_rate": [0.05, 0.1]}, CHAMPS_FICHE),
    ("C", "TF-IDF + régression logistique", modele_C,
     {"modele__C": [0.1, 1, 10, 100], "modele__class_weight": [None, "balanced"]}, [COLONNE_TEXTE]),
]
PREFERENCE_A = ["fiche + régression logistique", "fiche + arbre", "fiche + XGBoost"]


def scores(y_vrai, y_pred) -> dict:
    return {"exactitude": accuracy_score(y_vrai, y_pred),
            "f1_macro": f1_score(y_vrai, y_pred, average="macro", zero_division=0),
            "f1_ponderee": f1_score(y_vrai, y_pred, average="weighted", zero_division=0)}


def main():
    train, valid = charger_split("train"), charger_split("valid")
    y_train, y_valid = train[CIBLE], valid[CIBLE]
    print(f"train : {len(train)} tickets · valid : {len(valid)} tickets\n")
    plis = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)

    reglages, lignes, modeles = [], [], {}

    baseline = DummyClassifier(strategy="most_frequent").fit(train[CHAMPS_FICHE], y_train)
    lignes.append({"approche": "0", "modele": "baseline (classe majoritaire)",
                   **scores(y_valid, baseline.predict(valid[CHAMPS_FICHE]))})

    for approche, nom, construire, grille, colonnes in CANDIDATS:
        debut = time.time()
        recherche = GridSearchCV(construire(), grille, scoring="f1_macro", cv=plis, n_jobs=-1)
        recherche.fit(train[colonnes], y_train)   # refit=True : réentraîné sur tout train
        i = recherche.best_index_
        parametres = {k.removeprefix("modele__"): v for k, v in recherche.best_params_.items()}
        reglages.append({"approche": approche, "modele": nom, "meilleurs_parametres": parametres,
                         "f1_macro_cv": recherche.cv_results_["mean_test_score"][i],
                         "ecart_type_cv": recherche.cv_results_["std_test_score"][i],
                         "combinaisons": len(recherche.cv_results_["params"])})
        modeles[nom] = recherche.best_estimator_
        lignes.append({"approche": approche, "modele": nom,
                       **scores(y_valid, recherche.predict(valid[colonnes]))})
        print(f"{nom:32s} CV {reglages[-1]['f1_macro_cv']:.3f} ± {reglages[-1]['ecart_type_cv']:.3f} "
              f"· valid {lignes[-1]['f1_macro']:.3f} · {parametres} ({time.time() - debut:.0f} s)")

    # Approche B : rien à entraîner, les réponses du LLM sont déjà dans le cache.
    service_llm = pd.read_csv(DONNEES / "service_llm_valid.csv").set_index("id_source")["service"]
    lignes.append({"approche": "B", "modele": "LLM seul (Haiku)",
                   **scores(y_valid, valid["id_source"].map(service_llm))})

    RESULTATS.mkdir(exist_ok=True)
    pd.DataFrame(reglages).to_csv(RESULTATS / "reglage_cv.csv", index=False)
    resultats = pd.DataFrame(lignes)
    resultats.to_csv(RESULTATS / "valid.csv", index=False)
    print("\nSur VALID :\n" + resultats.round(3).to_string(index=False))

    # Choix du modèle final de A sur valid, avec préférence pour le plus simple à égalité.
    a = resultats[resultats["approche"] == "A"].set_index("modele")
    a_egalite = a[a["f1_macro"] >= a["f1_macro"].max() - EGALITE].index
    nom_final = next(n for n in PREFERENCE_A if n in a_egalite)
    final_A = modeles[nom_final]
    print(f"\nModèle final de A : {nom_final} (à égalité : {list(a_egalite)})")

    MODELES.mkdir(exist_ok=True)
    joblib.dump(final_A, MODELES / "classifieur.joblib")
    joblib.dump(modeles["fiche + arbre"], MODELES / "arbre.joblib")
    joblib.dump(modeles["TF-IDF + régression logistique"], MODELES / "tfidf.joblib")
    (RESULTATS / "modele_final_A.txt").write_text(nom_final + "\n")

    # Arbre lisible : affichage limité aux 4 premiers niveaux.
    arbre = modeles["fiche + arbre"]
    noms = list(arbre.named_steps["encodage"].get_feature_names_out())
    (RESULTATS / "arbre_A.txt").write_text(
        export_text(arbre.named_steps["modele"], feature_names=noms, max_depth=4))

    # Importance des champs (TP3 §8) : de combien chute la F1 macro sur valid
    # quand on mélange au hasard les valeurs d'un champ ?
    imp = permutation_importance(final_A, valid[CHAMPS_FICHE], y_valid, scoring="f1_macro",
                                 n_repeats=30, random_state=GRAINE, n_jobs=-1)
    importance = (pd.DataFrame({"champ": CHAMPS_FICHE, "baisse_f1_macro": imp.importances_mean,
                                "ecart_type": imp.importances_std})
                  .sort_values("baisse_f1_macro", ascending=False))
    importance.to_csv(RESULTATS / "importance_A.csv", index=False)
    print("\nImportance des champs (permutation, sur valid) :\n" + importance.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
