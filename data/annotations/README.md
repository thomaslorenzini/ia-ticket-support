# Annotation à la main des fiches

Expérience sur la partie générative : **le LLM remplit-il correctement la fiche ?**
On compare les fiches du LLM à celles remplies par deux humains, champ par champ.

## Les fichiers

| Fichier | Contenu |
|---|---|
| `annotation_thomas.xlsx` | à remplir par Thomas |
| `annotation_liam.xlsx` | à remplir par Lïam |
| `tickets_annotes.csv` | les `id_source` tirés (60 tickets de valid, graine 42), dans l'ordre des fichiers |

Les fichiers sont générés par `scripts/preparer_annotation.py`. Le script **n'écrase jamais** un fichier existant.

## Comment annoter

1. Ouvrir **son** fichier dans Excel ou LibreOffice Calc. Dans Numbers, les listes déroulantes risquent de ne pas être conservées (non vérifié).
2. Lire l'onglet **consigne** : la définition de chaque champ et les règles, qui sont **les mêmes que celles données au LLM**.
3. Pour chaque ticket, remplir les 7 cases avec la **liste déroulante**. Une valeur hors liste est refusée.
4. **D'abord les tickets 1 à 30 (en jaune) : c'est le minimum.** Les tickets 31 à 60 (en bleu) sont facultatifs, à faire s'il reste du temps.
5. Si tu hésites vraiment entre deux valeurs, choisis-en une et note l'autre dans la colonne `commentaire`.
6. Enregistrer en `.xlsx` (même nom), puis commit.

## Règles importantes

- **Annoter seul**, sans en parler à l'autre avant d'avoir fini : on mesure aussi votre accord entre vous.
- **Ne pas regarder** les fiches du LLM (`data/fiches_v1_*.csv`) ni le service réel du ticket avant d'avoir fini : sinon on recopie au lieu de juger.
- Ne te fonder que sur ce qui est écrit dans le ticket. Si l'information manque, choisir `none_or_unclear`, `other` ou `false`.
- `urgence_exprimee` : l'urgence que **le client exprime**, pas celle que tu estimes.

## Ce qu'on mesurera ensuite

Sur les tickets remplis **par les deux** (30, ou 60 si le lot 2 est fait) :

- l'**accord entre vous deux**, champ par champ (pourcentage et kappa de Cohen). Si deux humains ne sont d'accord qu'à 70 % sur un champ, on ne peut pas exiger mieux du LLM ;
- après mise en commun des désaccords, une **référence** ; puis la **justesse du LLM** par champ, en zero-shot et en few-shot.

Précision attendue : avec 30 tickets, une justesse d'environ 70 % a une marge d'environ ±16 points. Ce sont des ordres de grandeur.

## Lancer la mesure (une fois que les deux ont fini)

```bash
.venv/bin/python scripts/mesurer_annotation.py
```

1. Le script affiche l'accord entre vous deux et écrit `desaccords.csv`.
2. Remplissez ensemble la colonne `reference` de ce fichier, puis enregistrez-le sous le nom `reference.csv`.
3. Relancez le script : il calcule la justesse du LLM par champ, en zero-shot et en few-shot, avec un intervalle de confiance à 95 %. Les résultats sont dans `resultats/annotation/`.

Tant qu'un désaccord n'est pas tranché, il est exclu de la mesure pour ce champ. Si un seul fichier est rempli, le script saute l'accord et prend cet annotateur comme référence : c'est une limite à signaler.

**Ne lancez pas le script avant d'avoir fini d'annoter** : il lit les fiches du LLM.

## Méthode réellement suivie (1er décembre)

- **Thomas** : le lot 1 (tickets 1 à 30) a été **pré-annoté par Claude (Opus 5.5)**, sans voir les fiches du LLM évalué, et **annoté à la main par Thomas sur papier**, séparément. Les deux annotations ont été comparées : identiques sur les 210 cases. La pré-annotation d'origine, avec les hésitations de Claude (colonne `commentaire`), est gardée dans `preremplissage_claude_thomas.csv`.
- **Lïam** annote seul, sans pré-remplissage : son fichier sert de contrôle indépendant.

**Limites à signaler :**
- **Accord parfait Thomas–Claude (210 / 210).** C'est rassurant sur la clarté des tickets, mais deux annotateurs aussi d'accord restent rares : l'annotation de Lïam dira si c'est le cas pour un annotateur sans contact avec la pré-annotation.
- **Même famille de modèles.** Claude Opus et Claude Haiku (le LLM évalué) peuvent faire les mêmes erreurs. La référence de Thomas risque donc de favoriser Haiku. Comparer l'accord Haiku–Thomas avec l'accord Haiku–Lïam permet de le vérifier.
