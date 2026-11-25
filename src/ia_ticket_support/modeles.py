"""Les classifieurs du projet : définitions partagées par l'entraînement, l'évaluation et l'application.

- Approche A : fiche du LLM → OneHotEncoder → régression logistique, arbre ou XGBoost.
- Approche C : texte brut → TF-IDF → régression logistique.

Les modèles sont enregistrés avec joblib : toute classe utilisée ici doit être importable
depuis le package (et non définie dans un script), sinon le fichier ne se recharge pas.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ia_ticket_support.features import CHAMPS_FICHE, COLONNE_TEXTE

GRAINE = 42


class XGBEtiquettes(ClassifierMixin, BaseEstimator):
    """XGBoost qui accepte des classes en texte (noms de services).

    XGBClassifier n'accepte que des classes numérotées 0, 1, 2… : on encode à l'entraînement
    et on décode à la prédiction, pour que tous les modèles aient la même interface.
    """

    def __init__(self, n_estimators=200, max_depth=3, learning_rate=0.1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate

    def fit(self, X, y):
        self.encodeur_ = LabelEncoder().fit(y)
        self.classes_ = self.encodeur_.classes_
        self.modele_ = XGBClassifier(n_estimators=self.n_estimators, max_depth=self.max_depth,
                                     learning_rate=self.learning_rate, random_state=GRAINE,
                                     n_jobs=1, eval_metric="mlogloss")
        self.modele_.fit(X, self.encodeur_.transform(y))
        return self

    def predict_proba(self, X):
        return self.modele_.predict_proba(X)

    def predict(self, X):
        return self.encodeur_.inverse_transform(np.argmax(self.predict_proba(X), axis=1))


def encodeur_fiche() -> ColumnTransformer:
    """Chaque champ de la fiche est une catégorie : one-hot. Une valeur inconnue donne une ligne de zéros."""
    return ColumnTransformer([("fiche", OneHotEncoder(handle_unknown="ignore"), CHAMPS_FICHE)])


def modele_A_lr() -> Pipeline:
    return Pipeline([("encodage", encodeur_fiche()), ("modele", LogisticRegression(max_iter=3000))])


def modele_A_arbre() -> Pipeline:
    return Pipeline([("encodage", encodeur_fiche()),
                     ("modele", DecisionTreeClassifier(random_state=GRAINE))])


def modele_A_xgboost() -> Pipeline:
    return Pipeline([("encodage", encodeur_fiche()), ("modele", XGBEtiquettes())])


def modele_C() -> Pipeline:
    vectoriseur = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, stop_words="english")
    return Pipeline([("tfidf", ColumnTransformer([("texte", vectoriseur, COLONNE_TEXTE)])),
                     ("modele", LogisticRegression(max_iter=3000))])
