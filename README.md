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
- **Classification (IA prédictive) :** un classifieur entraîné sur les fiches de 1 200 tickets étiquetés prédit le service. Les champs passent par un `OneHotEncoder`, puis une régression logistique (un arbre de profondeur 4 sert à l'explication).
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

### Expérience sur les sorties structurées : le LLM remplit-il correctement la fiche ? *(provisoire)*

On compare les fiches de Haiku à une **référence annotée sur 30 tickets de valid** (tirés au hasard, graine 42), champ par champ, avec deux prompts : **zero-shot** (sans exemple) et **few-shot** (avec exemples). Script : `scripts/mesurer_annotation.py`, résultats dans `resultats/annotation/`. Mode d'emploi : [data/annotations/README.md](data/annotations/README.md).

**Construction de la référence :** Annotation à la main par Thomas. Lïam annotera les mêmes tickets seul également, pour mesurer l'accord entre annotateurs *(à venir)*.

Justesse de Haiku par champ, avec l'intervalle de confiance à 95 % (Wilson) :

| Champ | Zero-shot | Few-shot |
|---|---|---|
| `produit` | 73 % [56–86] | 70 % [52–83] |
| `type_probleme` | 77 % [59–88] | 80 % [63–90] |
| `nature` | 93 % [79–98] | 87 % [70–95] |
| `urgence_exprimee` | 83 % [66–93] | 77 % [59–88] |
| `ton` | 87 % [70–95] | 93 % [79–98] |
| `impact_large` | 93 % [79–98] | 97 % [83–99] |
| `mentionne_argent` | 100 % [89–100] | 100 % [89–100] |

- **Les exemples n'aident pas de façon mesurable :** tous les écarts entre zero-shot et few-shot (3 à 7 points) sont bien plus petits que les intervalles (environ ±15 points sur 30 tickets).
- **Les champs factuels sont fiables** (`mentionne_argent`, `impact_large`) ; **les champs de catégorie le sont moins** (`produit`, `type_probleme`). Plusieurs tickets ne rentrent bien dans aucune catégorie du schéma (pas de catégorie « performance », tickets sans demande) : une partie des erreurs vient du schéma plutôt que du LLM.
- **Lien avec la classification :** `type_probleme`, le champ qui porte l'essentiel du classifieur, est aussi l'un des moins justes (environ 1 ticket sur 4 faux). À l'inverse, `ton` est extrait correctement mais n'apporte rien au routage : la limite de l'approche A vient à la fois d'erreurs d'extraction et de champs peu utiles.

**Autres mesures sur la partie générative :** sans `temperature` (refusée par Haiku 5.5), 82 % des fiches ressortent identiques sur 50 tickets extraits deux fois. Le champ `nature` est d'accord avec la colonne `type` du jeu de données pour 69 % des tickets en zero-shot et 68 % en few-shot (400 tickets).

## Limites

- **Données probablement synthétiques et étiquettes bruitées** (par exemple une faille de sécurité d'hôpital envoyée aux Ressources humaines) : aucun modèle ne dépassera un plafond assez bas, et les résultats ne se transposent pas forcément à de vrais tickets.
- **Petits effectifs :** 400 tickets en test, dont 6 pour General Inquiry et 8 pour Human Resources. Un écart de quelques points entre approches peut n'être que du bruit.
- **La fiche perd de l'information :** A ne fait pas mieux que le texte brut (C), quel que soit le modèle (régression logistique, arbre, XGBoost). Plusieurs champs (`ton`, `impact_large`) n'apportent rien au routage.
- **Pas de `temperature` réglable** avec Haiku 5.5 : environ 1 fiche sur 5 change d'une extraction à l'autre. Les expériences restent reproductibles grâce au cache des fiches.
- **Évaluation de l'extraction sur 30 tickets seulement :** marge d'environ ±15 points par champ, et une référence établie par une seule personne tant que l'accord avec le second annotateur n'est pas mesuré.
