# Tri automatique de tickets de support

Projet du module d'IA (BUT 3) — sujet 5 : **classification × sorties structurées**.
Un LLM transforme un ticket rédigé librement en fiche structurée ; un classifieur entraîné sur ces fiches prédit le service destinataire. L'application compare cette approche à un LLM qui classe seul.

> 🚧 En construction. Feuille de route : [roadmap.md](roadmap.md) · Consignes : [projet-cours-utile/Projet.md](projet-cours-utile/Projet.md)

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
python scripts/entrainer_classifieur.py   # réentraîne et réécrit models/ et resultats/
```

## Structure du code

- `src/ia_ticket_support/llm.py` : schémas, prompts et appels au LLM (importé par les scripts et l'application).
- `src/ia_ticket_support/features.py` : préparation des données des classifieurs (fiche → X, texte brut).
- `scripts/` : préparation de l'échantillon, extractions LLM, entraînement des classifieurs, test de la clé.
- `models/` : classifieurs entraînés ; `resultats/` : scores et arbre lisible.
- `notebooks/01_exploration.ipynb` : exploration des données, fuite par paraphrases, diagnostic des fiches (sans appel au LLM).
- `app.py` : l'application Streamlit.

## Données

*À compléter :* [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (Hugging Face), licence **CC BY-NC 4.0** (usage non commercial). Version et échantillon utilisés à préciser.

## Rôle de chaque notion

*À compléter.*

## Résultats des expériences

*Provisoire : mesures sur **valid** (400 tickets). L'évaluation finale se fera une seule fois sur test.* Détails : [JOURNAL.md](JOURNAL.md).

| Approche | Exactitude | F1 macro |
|---|---|---|
| Baseline (classe majoritaire) | 0,29 | 0,05 |
| A · fiche du LLM → régression logistique | 0,37 | 0,20 |
| B · LLM seul | 0,29 | 0,20 |
| C · TF-IDF → régression logistique | 0,34 | 0,26 | LLM utilisé : `claude-haiku-5-5` (Anthropic), date des extractions à préciser.

## Limites

*À compléter.*
