# Tri automatique de tickets de support

Projet du module d'IA (BUT 3) — sujet 5 : **classification × sorties structurées**.
Un LLM transforme un ticket rédigé librement en fiche structurée ; un classifieur entraîné sur ces fiches prédit le service destinataire. L'application compare cette approche à un LLM qui classe seul.

Feuille de route : [roadmap.md](roadmap.md) · Consignes : [projet-cours-utile/Projet.md](projet-cours-utile/Projet.md)

## Installation

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[notebooks]"   # ou : uv pip install -r requirements.txt
cp .env.example .env    # puis renseigner ANTHROPIC_API_KEY dans .env
```

Vérifier la clé :

```bash
python scripts/test_llm.py
```

## Lancer l'application

```bash
streamlit run app.py
```

- Onglet **Démo** : fonctionne **sans clé**, sur les tickets de validation déjà passés par le LLM (`data/*.csv`).
- Onglet **Nouveau ticket** : demande `ANTHROPIC_API_KEY` dans `.env`.
- Les classifieurs sont entraînés hors de l'application, puis chargés depuis `models/` :

```bash
python scripts/entrainer_classifieur.py   # règle (validation croisée), compare sur valid, réécrit models/ et resultats/
```

## Structure du code

- `src/ia_ticket_support/llm.py` : schémas, prompts et appels au LLM (importé par les scripts et l'application).
- `src/ia_ticket_support/features.py` : préparation des données des classifieurs (fiche → X, texte brut).
- `src/ia_ticket_support/modeles.py` : définition des classifieurs (approches A et C).
- `scripts/` : préparation de l'échantillon, extractions LLM, entraînement des classifieurs, évaluation finale sur test, préparation de l'annotation, test de la clé.
- `models/` : classifieurs entraînés ; `resultats/` : scores et arbre lisible.
- `notebooks/01_exploration.ipynb` : exploration des données, fuite par paraphrases, diagnostic des fiches (sans appel au LLM).
- `data/annotations/` : fichiers d'annotation à la main des fiches, avec leur [mode d'emploi](data/annotations/README.md).
- `app.py` : l'application Streamlit.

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
- Les trois approches battent nettement la baseline. L'ordre **C ≥ A ≥ B** est le même en validation croisée, sur valid et sur test, mais les écarts (2 à 3 points) sont de l'ordre du bruit sur 400 tickets : **aucune approche ne se détache clairement.**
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

- **Deux humains ne s'accordent qu'une fois sur deux sur les champs flous** (`nature`, `urgence_exprimee`, kappa proche de 0) : les définitions du schéma sont ambiguës, même pour des humains. Sur ces champs, on ne peut pas exiger du LLM plus de constance que des annotateurs.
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
