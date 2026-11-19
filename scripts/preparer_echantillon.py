"""Construit l'échantillon de travail et son découpage train / valid / test.

Lancement, depuis la racine du dépôt :
    .venv/bin/python scripts/preparer_echantillon.py

Choix (à justifier dans le README) :
- fichier principal du jeu (version 5, 10 services, 3 priorités), tickets en anglais ;
- les tickets synthétiques contiennent beaucoup de PARAPHRASES (quasi-copies d'un même
  ticket, toujours avec le même service). Si une paraphrase est en entraînement et l'autre
  en test, le score mesure la mémoire du modèle, pas sa capacité à généraliser (fuite).
  On regroupe donc les tickets dont la similarité cosinus TF-IDF dépasse SEUIL
  (composantes connexes), et on ne garde qu'UN ticket par groupe ;
- échantillon de N_ECHANTILLON tickets, stratifié sur le service, découpé 60 / 20 / 20.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parent.parent
SOURCE = RACINE / "data/raw/aa_dataset-tickets-multi-lang-5-2-50-version.csv"
SORTIE = RACINE / "data/echantillon.csv"

SEUIL = 0.7          # au-delà : deux tickets sont considérés comme paraphrases
N_ECHANTILLON = 2000
GRAINE = 42


def groupes_de_paraphrases(textes: pd.Series, seuil: float) -> np.ndarray:
    """Numéro de groupe de chaque texte (composantes connexes du graphe de similarité)."""
    X = TfidfVectorizer(sublinear_tf=True, min_df=2).fit_transform(textes)
    lignes, colonnes = [], []
    for debut in range(0, X.shape[0], 2000):           # par blocs, pour la mémoire
        S = (X[debut:debut + 2000] @ X.T).tocoo()
        garde = (S.data > seuil) & (S.row + debut != S.col)
        lignes.extend(S.row[garde] + debut)
        colonnes.extend(S.col[garde])
    n = X.shape[0]
    graphe = sp.coo_matrix((np.ones(len(lignes)), (lignes, colonnes)), shape=(n, n))
    _, etiquettes = connected_components(graphe, directed=False)
    return etiquettes


def main() -> None:
    df = pd.read_csv(SOURCE)
    en = df[df["language"] == "en"].reset_index().rename(columns={"index": "id_source"})
    en["texte"] = en["subject"].fillna("") + "\n" + en["body"].fillna("")
    en["groupe"] = groupes_de_paraphrases(en["texte"], SEUIL)

    # Un ticket par groupe de paraphrases
    uniques = en.sample(frac=1, random_state=GRAINE).drop_duplicates("groupe")

    # Échantillon stratifié sur le service, puis découpage 60 / 20 / 20
    echantillon, _ = train_test_split(uniques, train_size=N_ECHANTILLON,
                                      stratify=uniques["queue"], random_state=GRAINE)
    reste, test = train_test_split(echantillon, test_size=0.2,
                                   stratify=echantillon["queue"], random_state=GRAINE)
    train, valid = train_test_split(reste, test_size=0.25,
                                    stratify=reste["queue"], random_state=GRAINE)
    echantillon = pd.concat([train.assign(split="train"), valid.assign(split="valid"),
                             test.assign(split="test")])

    colonnes = ["id_source", "split", "subject", "body", "queue", "priority", "type", "groupe"]
    echantillon[colonnes].sort_values("id_source").to_csv(SORTIE, index=False)

    print(f"{len(en)} tickets anglais -> {en['groupe'].nunique()} groupes de paraphrases "
          f"-> échantillon de {len(echantillon)} tickets")
    print(echantillon["split"].value_counts().to_string())
    print(f"Enregistré dans {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
