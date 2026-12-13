# Tri automatique de tickets de support

Projet du module d'IA (BUT 3) — sujet 5 : **classification × sorties structurées**.
Un LLM transforme un ticket rédigé librement en fiche structurée ; un classifieur entraîné sur ces fiches prédit le service destinataire. L'application compare cette approche à un LLM qui classe seul.

## En bref

- **Aucune approche ne se détache.** Fiche du LLM + classifieur (A), LLM seul (B) et TF-IDF sur le texte (C) battent tous la baseline, mais restent à 2 ou 3 points les uns des autres (F1 macro de 0,22 à 0,28 sur test), ce qui est de l'ordre du bruit sur 400 tickets.
- **La limite de A vient de la fiche, pas du modèle :** régression logistique, arbre et XGBoost font jeu égal, et un seul champ (`type_probleme`) porte presque tout le classifieur.
- **Le schéma est ambigu même pour des humains :** deux annotateurs ne s'accordent qu'une fois sur deux sur les champs flous. On ne peut pas exiger du LLM plus de constance qu'eux.

![L'application : la fiche produite par le LLM, puis le service prédit par les approches A, B et C](presentation/demo_app_diapo7.png)

*Onglet Démo, ticket n° 17 (service réel : Customer Service). A le trouve avec 29 % de probabilité ; B choisit Sales and Pre-Sales, C Technical Support.*

## Où trouver quoi

| Je cherche… | Où |
|---|---|
| L'application | `app.py` (Streamlit) |
| Le schéma de la fiche, les prompts, les appels au LLM | `src/ia_ticket_support/llm.py` |
| La préparation des données et les classifieurs | `src/ia_ticket_support/features.py`, `src/ia_ticket_support/modeles.py` |
| Les scripts (échantillon, extraction, entraînement, test, annotation) | `scripts/` (voir « Reproduire les expériences ») |
| Les classifieurs entraînés | `models/` |
| Les résultats sur test : scores, scores par service, matrices de confusion | `resultats/test/` |
| Le réglage (validation croisée), la comparaison sur valid, l'arbre lisible | `resultats/` |
| Les résultats de l'annotation à la main | `resultats/annotation/` ; fichiers et protocole dans `data/annotations/` ([mode d'emploi](data/annotations/README.md)) |
| L'échantillon et les fiches du LLM en cache | `data/` |
| L'exploration des données (fuite par paraphrases) | `notebooks/01_exploration.ipynb` |
| Les décisions datées et leur justification | [JOURNAL.md](JOURNAL.md) |
| La feuille de route du projet (étapes, expériences prévues, check-list) | [roadmap.md](roadmap.md) |
| Le diaporama de la soutenance | `presentation/` |

## Installation

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[notebooks]"   # ou : uv pip install -r requirements.txt
cp .env.example .env    # facultatif : renseigner ANTHROPIC_API_KEY dans .env
```

La clé n'est nécessaire que pour analyser un nouveau ticket ou relancer les extractions. Pour la vérifier :

```bash
python scripts/test_llm.py
```

## Lancer l'application

```bash
streamlit run app.py
```

- Onglet **Démo** : fonctionne **sans clé**, sur les 400 tickets de validation déjà passés par le LLM (`data/*.csv`).
- Onglet **Nouveau ticket** : demande `ANTHROPIC_API_KEY` dans `.env`. Le LLM remplit la fiche et choisit un service en direct (deux appels, moins d'un centime).
- Les classifieurs sont entraînés **hors de l'application** et chargés une fois depuis `models/` : rien n'est réentraîné au lancement.

## Reproduire les expériences

Inutile pour utiliser l'application : tous les résultats sont déjà dans le dépôt. Les scripts se lancent depuis la racine, dans cet ordre :

| Étape | Commande | Remarque |
|---|---|---|
| 1. Échantillon | `python scripts/preparer_echantillon.py` | Lit les fichiers bruts de `data/raw/`, que le notebook `01_exploration` télécharge. |
| 2. Extractions LLM | `python scripts/extraire_fiches.py --tache fiche --split train` (puis `valid`, `test`, et les tâches `fiche_fewshot` et `service`) | **Payant, clé requise** (environ 3 minutes et 0,60 $ pour tout). Les fiches sont déjà en cache dans `data/`. |
| 3. Classifieurs | `python scripts/entrainer_classifieur.py` | ⚠️ **Réécrit `models/` et `resultats/`.** |
| 4. Évaluation sur test | `python scripts/evaluer_test.py` | Refuse de se relancer (le test ne s'évalue qu'une fois), sauf avec `--forcer`. |
| 5. Annotation | `python scripts/mesurer_annotation.py` | Lit les fichiers remplis à la main dans `data/annotations/`. |

## Données

- **Source :** [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (Hugging Face), licence **CC BY-NC 4.0** (usage non commercial, citation de l'auteur).
- **Fichier retenu :** `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (version 5, 10 services), tickets **en anglais** uniquement (16 338). Cible : le service (`queue`).
- **Les tickets sont très probablement générés par une IA**, mais la fiche du jeu de données ne le dit pas : c'est une déduction. Indices : un ton toujours poli ou neutre (aucun client en colère), des produits incohérents (« Codecademy Nuendo »), et l'auteur propose par ailleurs un générateur de tickets synthétiques.
- **Les tickets contiennent beaucoup de paraphrases** : 46 % ont une quasi-copie, presque toujours avec le même service. Un découpage aléatoire gonfle donc les scores (voir Résultats). Les tickets sont regroupés en familles de paraphrases (similarité TF-IDF > 0,7), et l'échantillon n'en garde **qu'un par famille**.
- **Échantillon :** 2 000 tickets, stratifiés sur le service, découpés en 1 200 (train) / 400 (valid) / 400 (test) : `data/echantillon.csv`, produit par `scripts/preparer_echantillon.py`. Les fichiers bruts (`data/raw/`) ne sont pas dans le dépôt : le notebook `01_exploration` les télécharge.
- **Fiches LLM en cache :** `data/fiches_v1_*.csv` et `data/service_llm_*.csv`, extraites le **19 novembre 2026** avec `claude-haiku-5-5`.

## Rôle de chaque notion

- **Sorties structurées (IA générative) :** le LLM lit le ticket et remplit une **fiche** conforme à un schéma Pydantic : 7 champs à valeurs fixées (`Literal`, booléens), par exemple le produit, le type de problème, l'urgence exprimée et le ton. Le format est garanti, pas le contenu : c'est pourquoi on l'évalue. Aucun champ ne nomme un service, sinon le classifieur recopierait le LLM.
- **Classification (IA prédictive) :** un classifieur entraîné sur les fiches de 1 200 tickets étiquetés prédit le service. Les champs passent par un `OneHotEncoder`, puis une régression logistique (un arbre de décision, affiché sur ses 4 premiers niveaux dans `resultats/arbre_A.txt`, sert à l'explication).
- **Les deux sont nécessaires :** sans le LLM, le classifieur n'a pas de variables (il ne lit pas le texte) ; sans le classifieur, il ne reste qu'un LLM qui classe seul, c'est-à-dire l'approche à laquelle on se compare.

Approches comparées : **A** (LLM → fiche → classifieur, notre application), **B** (LLM seul, comparaison imposée par le sujet), **C** (TF-IDF + régression logistique sur le texte brut, référence sans LLM) et une baseline (classe majoritaire).

## Nos choix et pourquoi

Détails et alternatives écartées : [JOURNAL.md](JOURNAL.md).

| Choix | Pourquoi |
|---|---|
| Un seul ticket par famille de paraphrases | Sinon une copie est en entraînement et l'autre en test : le modèle *reconnaît* au lieu de *généraliser*. TF-IDF passe de 0,58 de F1 macro (découpage aléatoire) à 0,30–0,36 une fois la fuite retirée. |
| Champs de la fiche en `Literal` ou booléens | Le LLM ne peut répondre que dans une liste fermée : des catégories propres pour le `OneHotEncoder`, sans valeur inventée ni faute de frappe. |
| Aucun champ ne nomme un service | Sinon A ne ferait que recopier la réponse du LLM, et la comparaison avec B n'aurait plus de sens. |
| `OneHotEncoder` + régression logistique | Les champs sont des catégories sans ordre. Sur valid, régression logistique, arbre et XGBoost sont à égalité (écart de F1 macro < 0,02) : on garde le plus simple, qui donne aussi des probabilités affichées dans l'application. |
| F1 macro comme métrique principale | Les services sont déséquilibrés : répondre toujours Technical Support donne 29 % d'exactitude mais 0,05 de F1 macro. La F1 macro compte chaque service autant, même les rares. |
| Réglage en validation croisée sur train, choix sur valid, test évalué une seule fois | Régler ou choisir un modèle d'après le test, c'est tricher sans le vouloir. Le script d'évaluation refuse de se relancer. |
| Prompt zero-shot dans l'application | Le prompt few-shot (3 exemples) ne fait pas mieux de façon mesurable, pour un prompt plus long. |
| B ne reçoit que le nom des services | Pas de description rédigée par nous, pour ne pas l'avantager ni le désavantager artificiellement. |
| Claude Haiku 5.5 | Peu cher, rapide, gère les sorties structurées. Pas de `temperature` réglable : la stabilité vient du schéma fermé, d'un `effort` à `low` et du cache des fiches. |

## Résultats des expériences

### Expérience principale (classification) : évaluation finale sur test

400 tickets jamais utilisés pour entraîner ni régler les modèles, évalués **une seule fois** (`scripts/evaluer_test.py`, résultats dans `resultats/test/`). Hyperparamètres choisis par validation croisée à 5 plis sur train, modèle final choisi sur valid. Détails : [JOURNAL.md](JOURNAL.md).

| Approche | Exactitude | F1 macro |
|---|---|---|
| Baseline (classe majoritaire) | 0,29 | 0,05 |
| A · fiche du LLM → régression logistique | **0,37** | 0,25 |
| B · LLM seul | 0,31 | 0,22 |
| C · TF-IDF → régression logistique | 0,36 | **0,28** |

- **Métrique principale : la F1 macro**, parce que les services sont déséquilibrés : chaque service compte autant, même les rares.
- Les trois approches battent nettement la baseline. En F1 macro, C devance A en validation croisée, sur valid et sur test, et A devance B sur valid et sur test (B n'a rien à entraîner, donc pas de validation croisée). Mais les écarts (2 à 3 points) sont de l'ordre du bruit sur 400 tickets : **aucune approche ne se détache clairement.**
- **Le LLM seul ne connaît pas les conventions de ce support** : il ne prédit jamais Customer Service et envoie 77 tickets à Sales and Pre-Sales, qui n'en a que 12.
- Pour A, la régression logistique, un arbre et XGBoost sont à égalité : **la limite vient de la fiche, pas du modèle.** Le champ `type_probleme` porte l'essentiel du modèle ; `ton` et `impact_large` n'apportent rien (importance par permutation).
- Tous réussissent Billing and Payments et Service Outages ; aucun ne trouve General Inquiry (6 tickets) ni Human Resources (8) ; Technical, IT et Product Support se confondent (matrices de confusion dans `resultats/test/`).

LLM utilisé : `claude-haiku-5-5` (Anthropic), extractions du 19 novembre 2026.

**Exploration (notebook `01_exploration`) :** avec un découpage aléatoire, TF-IDF atteint 0,58 de F1 macro ; en gardant les paraphrases du même côté, il retombe entre 0,30 et 0,36. C'est la raison de l'échantillon à un ticket par famille.

### Expérience sur les sorties structurées : le LLM remplit-il correctement la fiche ?

**Protocole :** 30 tickets de valid tirés au hasard (graine 42). Thomas et Lïam ont rempli la fiche **chacun de leur côté**, avec les mêmes consignes que le LLM. On mesure leur accord, puis on compare les fiches de Haiku à chacun d'eux, champ par champ, avec deux prompts : **zero-shot** (sans exemple) et **few-shot** (avec exemples). Script : `scripts/mesurer_annotation.py`, résultats dans `resultats/annotation/`. Mode d'emploi : [data/annotations/README.md](data/annotations/README.md).

Accord entre les deux annotateurs (`accord.csv`) et justesse de Haiku en zero-shot par rapport à chacun d'eux (`justesse_par_annotateur.csv`). Le kappa de Cohen corrige l'accord du hasard : 0 = pas mieux que le hasard, 1 = accord parfait.

| Champ | Accord Thomas / Lïam (kappa) | Haiku / Thomas | Haiku / Lïam |
|---|---|---|---|
| `mentionne_argent` | 97 % (0,65) | 100 % [89–100] | 97 % [83–99] |
| `impact_large` | 73 % (0,17) | 93 % [79–98] | 73 % [56–86] |
| `produit` | 67 % (0,56) | 73 % [56–86] | 53 % [36–70] |
| `ton` | 63 % (0,32) | 87 % [70–95] | 57 % [39–73] |
| `type_probleme` | 57 % (0,49) | 77 % [59–88] | 57 % [39–73] |
| `nature` | 50 % (0,18) | 93 % [79–98] | 53 % [36–70] |
| `urgence_exprimee` | 50 % (0,09) | 83 % [66–93] | 60 % [42–75] |

Entre crochets : intervalle de confiance à 95 % (Wilson), environ ±15 points sur 30 tickets.

- **Deux humains ne s'accordent qu'une fois sur deux sur les champs flous** (`nature`, `urgence_exprimee` : kappa de 0,18 et 0,09, à peine mieux que le hasard) : les définitions du schéma sont ambiguës, même pour des humains. Sur ces champs, on ne peut pas exiger du LLM plus de constance que des annotateurs.
- **La justesse du LLM dépend de qui sert de référence :** 20 à 40 points d'écart entre Thomas et Lïam sur la plupart des champs. Il n'y a donc pas un score de justesse unique par champ. Une partie de l'écart vient de consignes appliquées différemment : par exemple, 11 tickets classés `low` en urgence par Thomas sont `medium` pour Lïam.
- **Seul `mentionne_argent` est fiable pour tout le monde** (97 à 100 %).
- **Les exemples n'aident pas de façon mesurable**, quelle que soit la référence : les écarts entre zero-shot et few-shot (0 à 7 points) restent dans les intervalles.
- **Lien avec la classification :** `type_probleme`, le champ qui porte l'essentiel du classifieur, est aussi l'un de ceux sur lesquels humains et LLM s'accordent le moins (57 à 77 %). À l'inverse, `ton` n'apporte rien au routage. La limite de l'approche A vient à la fois d'un schéma ambigu, d'erreurs d'extraction et de champs peu utiles.
- **Désaccords non tranchés :** les 73 désaccords entre annotateurs sont listés dans `data/annotations/desaccords.csv`, mais n'ont pas été mis en commun. Il n'y a donc pas de référence commune. Le fichier `justesse.csv`, calculé sur les seules cases où les deux annotateurs sont d'accord (15 à 29 tickets selon le champ), ne garde que les cas faciles : il surestime la justesse et n'est pas utilisé ici.

**Autres mesures sur la partie générative :** sans `temperature` (refusée par Haiku 5.5), 82 % des fiches ressortent identiques sur 50 tickets extraits deux fois. Le champ `nature` est d'accord avec la colonne `type` du jeu de données pour 69 % des tickets en zero-shot et 68 % en few-shot (400 tickets).

## Limites

- **Données probablement synthétiques et étiquettes bruitées** (par exemple une faille de sécurité d'hôpital envoyée aux Ressources humaines) : aucun modèle ne dépassera un plafond assez bas, et les résultats ne se transposent pas forcément à de vrais tickets.
- **Petits effectifs :** 400 tickets en test, dont 6 pour General Inquiry et 8 pour Human Resources. Un écart de quelques points entre approches peut n'être que du bruit.
- **La fiche perd de l'information :** A ne fait pas mieux que le texte brut (C), quel que soit le modèle (régression logistique, arbre, XGBoost). Plusieurs champs (`ton`, `impact_large`) n'apportent rien au routage.
- **Pas de `temperature` réglable** avec Haiku 5.5 : environ 1 fiche sur 5 change d'une extraction à l'autre. Les expériences restent reproductibles grâce au cache des fiches.
- **Évaluation de l'extraction sur 30 tickets seulement :** marge d'environ ±15 points par champ. Les deux annotateurs s'accordent mal sur les champs flous et leurs désaccords n'ont pas été tranchés : la justesse du LLM est donnée par rapport à chacun d'eux, sans référence commune.
- **Les tickets partent vers une API externe :** sur de vrais tickets, qui contiennent des données personnelles, ce ne serait pas acceptable en l'état.

### Ce qu'on ferait autrement

- **Tester sur de vrais tickets**, pour savoir si les conclusions tiennent hors d'un jeu synthétique.
- **Donner au classifieur la fiche et le texte**, au lieu de choisir entre les deux : la fiche résume, le texte garde le détail.
- **Revoir le schéma :** trancher les désaccords d'annotation, préciser les définitions des champs flous (`nature`, `urgence_exprimee`) et retirer les champs inutiles au routage (`ton`, `impact_large`).
- **Utiliser un LLM local** pour garder les données chez soi.
