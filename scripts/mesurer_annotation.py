"""Expérience sur la partie générative : le LLM remplit-il correctement la fiche ?

Lancement, depuis la racine du dépôt, UNIQUEMENT quand les annotateurs ont fini :
    .venv/bin/python scripts/mesurer_annotation.py

(Le script lit les fiches du LLM et les affiche : le lancer avant d'avoir fini d'annoter,
c'est se faire influencer.)

Entrées (data/annotations/) :
- annotation_thomas.xlsx, annotation_liam.xlsx : remplis à la main (scripts/preparer_annotation.py) ;
- reference.csv (facultatif) : les décisions prises ensemble sur les désaccords.

Déroulé, sur les tickets dont les 7 champs sont remplis :
1. Accord entre annotateurs, champ par champ : pourcentage d'accord et kappa de Cohen
   (l'accord corrigé du hasard : 0 = pas mieux que le hasard, 1 = accord parfait).
   Si un seul fichier est rempli, cette étape est sautée (limite à signaler).
2. Référence : la valeur commune quand les deux sont d'accord ; sinon la décision de
   reference.csv. Un désaccord pas encore tranché est exclu de la mesure pour ce champ.
   Le script écrit desaccords.csv : la colonne `reference` est à remplir ensemble, puis
   à enregistrer sous le nom reference.csv.
3. Justesse du LLM par champ, en zero-shot (fiches_v1_valid.csv) et en few-shot
   (fiches_v1_fewshot_valid.csv), avec un intervalle de confiance à 95 % (Wilson) :
   sur 30 tickets, il fait environ ±15 points. Deux justesses dont les intervalles se
   recouvrent largement ne sont pas différentes.

Sorties dans resultats/annotation/ : accord.csv, justesse.csv, erreurs_llm.csv.
"""

import sys
from math import sqrt
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))  # package dans src/, utilisable sans « pip install -e . »
from ia_ticket_support.features import CHAMPS_FICHE, DONNEES  # noqa: E402

DOSSIER = DONNEES / "annotations"
SORTIES = RACINE / "resultats" / "annotation"
ANNOTATEURS = ["thomas", "liam"]
VARIANTES_LLM = {"zero-shot": "fiches_v1_valid.csv", "few-shot": "fiches_v1_fewshot_valid.csv"}


def normaliser(valeur) -> str | None:
    """Tout est ramené à du texte en minuscules. Excel peut enregistrer true / false comme de
    vrais booléens, que pandas relit en 1.0 / 0.0 quand la colonne a des cases vides."""
    if pd.isna(valeur) or str(valeur).strip() == "":
        return None
    texte = str(valeur).strip().lower()
    return {"1": "true", "1.0": "true", "0": "false", "0.0": "false"}.get(texte, texte)


def lire_annotations(annotateur: str) -> pd.DataFrame | None:
    """Les tickets entièrement remplis par cet annotateur (index : id_source), ou None si aucun."""
    chemin = DOSSIER / f"annotation_{annotateur}.xlsx"
    if not chemin.exists():
        return None
    df = pd.read_excel(chemin, sheet_name="annotation").set_index("id_source")
    df = df[CHAMPS_FICHE].map(normaliser)
    partiels = df.notna().any(axis=1) & df.isna().any(axis=1)
    if partiels.any():
        print(f"  {annotateur} : {partiels.sum()} ticket(s) à moitié remplis, ignorés "
              f"(id_source {list(df.index[partiels])})")
    complets = df[df.notna().all(axis=1)]
    return complets if len(complets) else None


def wilson(succes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance à 95 % d'une proportion, correct même près de 0 ou de 1."""
    if n == 0:
        return float("nan"), float("nan")
    p = succes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    marge = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - marge, centre + marge


def mesurer_accord(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accord champ par champ, et la liste des désaccords à trancher ensemble."""
    lignes, desaccords = [], []
    for champ in CHAMPS_FICHE:
        x, y = a[champ], b[champ]
        lignes.append({
            "champ": champ, "n": len(x),
            "accord": (x == y).mean(),
            # kappa indéfini si les deux n'utilisent qu'une seule et même valeur
            "kappa": cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else float("nan"),
        })
        for id_source in x.index[x != y]:
            desaccords.append({"id_source": id_source, "champ": champ,
                               ANNOTATEURS[0]: x[id_source], ANNOTATEURS[1]: y[id_source],
                               "reference": None})
    return pd.DataFrame(lignes), pd.DataFrame(desaccords)


def construire_reference(a: pd.DataFrame, b: pd.DataFrame | None) -> pd.DataFrame:
    """La référence : valeurs communes, plus les désaccords tranchés dans reference.csv."""
    if b is None:
        return a.copy()
    reference = a.where(a == b)  # NaN là où les deux ne sont pas d'accord
    chemin = DOSSIER / "reference.csv"
    if chemin.exists():
        decisions = pd.read_csv(chemin).dropna(subset=["reference"])
        for d in decisions.itertuples():
            if d.id_source in reference.index:
                reference.loc[d.id_source, d.champ] = normaliser(d.reference)
    return reference


def mesurer_justesse(reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    lignes, erreurs = [], []
    for variante, fichier in VARIANTES_LLM.items():
        fiches = pd.read_csv(DONNEES / fichier).set_index("id_source")
        fiches = fiches.loc[reference.index, CHAMPS_FICHE].map(normaliser)
        for champ in CHAMPS_FICHE:
            ref = reference[champ].dropna()
            llm = fiches.loc[ref.index, champ]
            justes = int((llm == ref).sum())
            bas, haut = wilson(justes, len(ref))
            lignes.append({"variante": variante, "champ": champ, "n": len(ref),
                           "justesse": justes / len(ref) if len(ref) else float("nan"),
                           "ic95_bas": bas, "ic95_haut": haut})
            for id_source in ref.index[llm != ref]:
                erreurs.append({"variante": variante, "id_source": id_source, "champ": champ,
                                "reference": ref[id_source], "llm": llm[id_source]})
    return pd.DataFrame(lignes), pd.DataFrame(erreurs)


def mesurer_corrections(remplis: dict[str, pd.DataFrame]) -> None:
    """Si un fichier a été pré-rempli par Claude puis relu, combien de cases le relecteur a changées.
    Peu de corrections peut vouloir dire que Claude avait raison, ou que le relecteur a suivi
    sans juger (biais d'ancrage) : à signaler dans les limites."""
    for nom, df in remplis.items():
        chemin = DOSSIER / f"preremplissage_claude_{nom}.csv"
        if not chemin.exists():
            continue
        pre = pd.read_csv(chemin).set_index("id_source")[CHAMPS_FICHE].map(normaliser)
        communs = df.index.intersection(pre.index)
        changes = (df.loc[communs] != pre.loc[communs]).mean()
        print(f"\n   {nom} : fichier pré-rempli par Claude puis relu ({len(communs)} tickets). "
              "Part des cases modifiées par le relecteur :")
        print("   " + ", ".join(f"{c} {v:.0%}" for c, v in changes.items()))


def main() -> None:
    SORTIES.mkdir(parents=True, exist_ok=True)
    pd.options.display.float_format = "{:.2f}".format
    annotations = {nom: lire_annotations(nom) for nom in ANNOTATEURS}
    remplis = {nom: df for nom, df in annotations.items() if df is not None}
    if not remplis:
        sys.exit("Aucun ticket entièrement annoté : rien à mesurer.")

    if len(remplis) == 2:
        a, b = remplis[ANNOTATEURS[0]], remplis[ANNOTATEURS[1]]
        communs = a.index.intersection(b.index)
        a, b = a.loc[communs], b.loc[communs]
        print(f"\n1. Accord entre annotateurs ({len(communs)} tickets remplis par les deux)")
        accord, desaccords = mesurer_accord(a, b)
        accord.to_csv(SORTIES / "accord.csv", index=False)
        print(accord.to_string(index=False))
        desaccords.to_csv(DOSSIER / "desaccords.csv", index=False)
        print(f"   {len(desaccords)} désaccords écrits dans {DOSSIER / 'desaccords.csv'} : remplir la "
              "colonne `reference` ensemble, puis l'enregistrer sous le nom reference.csv.")
    else:
        nom = next(iter(remplis))
        a, b = remplis[nom], None
        print(f"\n1. Accord entre annotateurs : sauté, seul {nom} a annoté ({len(a)} tickets).")
        print("   Limite à signaler : la référence est l'avis d'une seule personne.")

    mesurer_corrections(remplis)
    reference = construire_reference(a, b)
    non_tranches = int(reference.isna().sum().sum())
    print(f"\n2. Référence : {len(reference)} tickets"
          + (f", {non_tranches} désaccord(s) pas encore tranché(s), exclus" if non_tranches else ""))

    justesse, erreurs = mesurer_justesse(reference)
    justesse.to_csv(SORTIES / "justesse.csv", index=False)
    erreurs.to_csv(SORTIES / "erreurs_llm.csv", index=False)
    print("\n3. Justesse du LLM par champ (IC à 95 %, Wilson)")
    tableau = justesse.pivot(index="champ", columns="variante", values="justesse").loc[CHAMPS_FICHE]
    tableau["n"] = justesse.groupby("champ")["n"].first()
    print(tableau.to_string())
    print(f"\nDétail et intervalles : {SORTIES / 'justesse.csv'}\nErreurs du LLM : {SORTIES / 'erreurs_llm.csv'}")


if __name__ == "__main__":
    main()
