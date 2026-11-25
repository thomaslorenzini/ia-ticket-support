"""Entraîne les classifieurs sur TRAIN, les compare sur VALID et les enregistre dans models/.

Lancement, depuis la racine du dépôt :
    .venv/bin/python scripts/entrainer_classifieur.py

Approches comparées (sur valid uniquement ; test est réservé à l'évaluation finale) :
- baseline : la classe majoritaire (DummyClassifier) ;
- A        : fiche du LLM → OneHotEncoder → régression logistique (et un arbre peu profond, lisible) ;
- B        : le LLM choisit seul le service (déjà calculé : data/service_llm_valid.csv) ;
- C        : texte brut → TF-IDF → régression logistique.

Seul réglage à ce stade : `class_weight` (None ou "balanced") des régressions logistiques,
choisi sur valid d'après la F1 macro (à égalité, d'après l'exactitude). Le reste (C, profondeur, XGBoost) viendra à l'étape des expériences.

Sorties :
- models/classifieur.joblib : approche A (régression logistique), chargé par l'application ;
- models/arbre.joblib       : approche A (arbre), pour l'exposé ;
- models/tfidf.joblib       : approche C ;
- resultats/valid_etape1.csv et resultats/arbre_A.txt.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.features import (  # noqa: E402
    CHAMPS_FICHE, CIBLE, COLONNE_TEXTE, DONNEES, MODELES, charger_split)

RESULTATS = RACINE / "resultats"
GRAINE = 42
EGALITE = 0.02   # écart de F1 macro en dessous duquel deux réglages sont jugés équivalents


def encodeur_fiche() -> ColumnTransformer:
    """Chaque champ de la fiche est une catégorie : one-hot. Une valeur inconnue donne une ligne de zéros."""
    return ColumnTransformer([("fiche", OneHotEncoder(handle_unknown="ignore"), CHAMPS_FICHE)])


def modele_A_lr(class_weight) -> Pipeline:
    return Pipeline([("encodage", encodeur_fiche()),
                     ("lr", LogisticRegression(max_iter=2000, class_weight=class_weight))])


def modele_A_arbre() -> Pipeline:
    # Profondeur 4 : au plus 16 feuilles, assez petit pour être lu en cours.
    return Pipeline([("encodage", encodeur_fiche()),
                     ("arbre", DecisionTreeClassifier(max_depth=4, class_weight="balanced",
                                                      random_state=GRAINE))])


def modele_C(class_weight) -> Pipeline:
    vectoriseur = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
    return Pipeline([("tfidf", ColumnTransformer([("texte", vectoriseur, COLONNE_TEXTE)])),
                     ("lr", LogisticRegression(max_iter=2000, class_weight=class_weight))])


def scores(y_vrai, y_pred) -> dict:
    return {"exactitude": accuracy_score(y_vrai, y_pred),
            "f1_macro": f1_score(y_vrai, y_pred, average="macro", zero_division=0),
            "f1_ponderee": f1_score(y_vrai, y_pred, average="weighted", zero_division=0)}


def main():
    train, valid = charger_split("train"), charger_split("valid")
    y_train, y_valid = train[CIBLE], valid[CIBLE]
    print(f"train : {len(train)} tickets · valid : {len(valid)} tickets\n")

    lignes, modeles = [], {}

    def evaluer(nom, approche, modele, X_train, X_valid, reglage=""):
        modele.fit(X_train, y_train)
        lignes.append({"approche": approche, "modele": nom, "reglage": reglage,
                       **scores(y_valid, modele.predict(X_valid))})
        modeles[(nom, reglage)] = modele

    X_fiche_tr, X_fiche_va = train[CHAMPS_FICHE], valid[CHAMPS_FICHE]
    X_texte_tr, X_texte_va = train[[COLONNE_TEXTE]], valid[[COLONNE_TEXTE]]

    evaluer("baseline", "0", DummyClassifier(strategy="most_frequent"), X_fiche_tr, X_fiche_va)
    for cw in (None, "balanced"):
        evaluer("fiche + LR", "A", modele_A_lr(cw), X_fiche_tr, X_fiche_va, f"class_weight={cw}")
    evaluer("fiche + arbre (prof. 4)", "A", modele_A_arbre(), X_fiche_tr, X_fiche_va, "class_weight=balanced")
    for cw in (None, "balanced"):
        evaluer("TF-IDF + LR", "C", modele_C(cw), X_texte_tr, X_texte_va, f"class_weight={cw}")

    # Approche B : rien à entraîner, les réponses du LLM sont déjà dans le cache.
    service_llm = pd.read_csv(DONNEES / "service_llm_valid.csv").set_index("id_source")["service"]
    lignes.append({"approche": "B", "modele": "LLM seul (Haiku)", "reglage": "",
                   **scores(y_valid, valid["id_source"].map(service_llm))})

    resultats = pd.DataFrame(lignes)
    RESULTATS.mkdir(exist_ok=True)
    resultats.to_csv(RESULTATS / "valid_etape1.csv", index=False)
    print(resultats.round(3).to_string(index=False))

    # Choix du réglage sur valid : la F1 macro d'abord ; si deux réglages sont à égalité
    # (écart < EGALITE, bien en dessous du bruit sur 400 tickets), on garde la meilleure exactitude.
    def meilleur(nom):
        candidats = resultats[resultats["modele"] == nom]
        a_egalite = candidats[candidats["f1_macro"] >= candidats["f1_macro"].max() - EGALITE]
        reglage = a_egalite.loc[a_egalite["exactitude"].idxmax(), "reglage"]
        return modeles[(nom, reglage)], reglage

    MODELES.mkdir(exist_ok=True)
    a_lr, reglage_a = meilleur("fiche + LR")
    c_lr, reglage_c = meilleur("TF-IDF + LR")
    arbre = modeles[("fiche + arbre (prof. 4)", "class_weight=balanced")]
    joblib.dump(a_lr, MODELES / "classifieur.joblib")
    joblib.dump(arbre, MODELES / "arbre.joblib")
    joblib.dump(c_lr, MODELES / "tfidf.joblib")
    print(f"\nEnregistrés : A = fiche + LR ({reglage_a}), arbre, C = TF-IDF + LR ({reglage_c})")

    noms = list(arbre.named_steps["encodage"].get_feature_names_out())
    texte_arbre = export_text(arbre.named_steps["arbre"], feature_names=noms, max_depth=4)
    (RESULTATS / "arbre_A.txt").write_text(texte_arbre)


if __name__ == "__main__":
    main()
