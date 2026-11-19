# Journal du projet

Ce fichier garde la trace de **ce qui a été fait, pourquoi, et ce que ça a donné**. Il sert à préparer le README, l'exposé et les réponses au jury (« pourquoi ce choix ? »).

Convention : **Fait** = mesuré ou vérifié · **Hypothèse** = à vérifier · **Choix** = décision prise, avec sa justification.

---

## 2026-11-19 — Mise en place

### Choix du LLM : Claude Haiku 5.5 (`claude-haiku-5-5`) par l'API Anthropic

- **Pourquoi :**
  - l'offre gratuite de Mistral n'autorisait pas de clé d'API sur notre compte (plan « Free ») ;
  - Gemini en gratuit est limité à environ 20 requêtes par jour (`Fournisseurs_LLM.md`) ;
  - Haiku est peu cher, rapide, et gère les sorties structurées.
- **Écarts avec le cours (TP6) :**
  - SDK `anthropic` au lieu de `openai` ;
  - `client.messages.parse(..., output_format=Schema)` au lieu de `client.chat.completions.parse(..., response_format=Schema)` ;
  - **pas de `temperature`** : Haiku 5.5 la refuse (erreur 400). La stabilité vient de la sortie structurée (`Literal`), d'un `effort` à `low` et du cache des fiches.
- **Réflexion (`effort`) :** réglée à `low`. Pour une extraction simple, raisonner davantage coûte des tokens pour un gain incertain (TP6 §5.1). Comparer `low` et `medium` est une piste d'expérience.
- **Plan B pour la soutenance :** Ollama en local avec `ministral-3:3b` (16 Go de RAM suffisent), ou des exemples dont la réponse est déjà en cache.
- **Pas de fine-tuning :** ce n'est pas la notion évaluée, et un LLM fine-tuné ferait le travail du classifieur, ce qui fausserait la comparaison.

### Environnement et premier appel

- Python 3.12 dans `.venv/` ; dépendances dans `requirements.txt`.
- Clé dans `.env`, exclu par `.gitignore` ; modèle publiable dans `.env.example`.
- **Fait :** appel de test (`scripts/test_llm.py`) : sortie structurée correcte en 2 s.
- **Fait (limites de débit du compte) :** 4 000 requêtes, 2 M de tokens envoyés et 400 000 tokens produits **par minute**. Le débit n'est pas une contrainte pour ce projet.

---

## 2026-11-19 — Exploration des données

### Le jeu de données

Source : [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets), licence CC BY-NC 4.0. Fichiers bruts dans `data/raw/`, exclus de git.

- **Fait :** le dépôt contient 3 fichiers :

  | Fichier | Tickets | Services | Priorités | Langues |
  |---|---|---|---|---|
  | `aa_dataset-tickets-multi-lang-5-2-50-version.csv` (version 5) | 28 587 | 10 | 3 | en, de |
  | `dataset-tickets-multi-lang-4-20k.csv` (version 4) | 20 000 | 10 | 3 | en, de |
  | `dataset-tickets-german_normalized_50_5_2.csv` | 13 178 | 42 | 5 | de |

  Les « 52 services » affichés par Hugging Face sont la somme de 10 et de 42 : c'était un mélange de fichiers.
- **Choix :** fichier version 5, **tickets en anglais uniquement** (16 338 tickets), cible = **service** (`queue`).
- **Fait :**
  - services déséquilibrés : Technical Support 29 %, General Inquiry 1,4 % ;
  - tickets d'environ 400 caractères en moyenne ;
  - 16 % sans sujet ;
  - aucun doublon exact.
- **Fait (lecture de tickets) :** les tickets sont **synthétiques**. Ce sont des entreprises qui écrivent au sujet de leurs systèmes (analyse de données, sécurité, intégrations SaaS), pas des particuliers.
- **Fait :** **les étiquettes sont bruitées.** Exemples lus :
  - une faille de sécurité d'hôpital envoyée aux Ressources humaines ;
  - une intégration Magento envoyée aux Retours et échanges ;
  - une stratégie marketing envoyée au Service client.

### Découverte majeure : les paraphrases

- **Fait :** pour chaque ticket anglais, on a calculé la similarité cosinus TF-IDF avec son plus proche voisin :
  - médiane : 0,79 ;
  - **46 % des tickets ont un voisin à plus de 0,8, et ce voisin a le même service dans 100 % des cas.**

  Le générateur a produit plusieurs reformulations d'un même ticket.
- **Pourquoi c'est grave :** si une paraphrase est en entraînement et l'autre en test, le modèle *reconnaît* le ticket au lieu de *généraliser*. C'est une **fuite de données** (TP2 §3.1).
- **Fait (mesure de la fuite)**, avec TF-IDF + régression logistique sur le service :

  | Découpage | Exactitude | F1 macro |
  |---|---|---|
  | baseline (classe majoritaire) | 0,29 | 0,04 |
  | aléatoire (naïf) | 0,53 | 0,54 |
  | par groupe de paraphrases, seuil 0,5 | 0,38 | 0,35 |
  | par groupe de paraphrases, seuil 0,6 | 0,33 | 0,28 |
  | par groupe de paraphrases, seuil 0,7 | 0,35 | 0,32 |

  → Le score honnête du texte brut est d'environ **0,30 de F1 macro**, pas 0,54.
- **Fait (autres cibles, découpage naïf, donc gonflé) :** F1 macro de 0,63 pour la priorité et 0,87 pour le type.

### Construction de l'échantillon (`scripts/preparer_echantillon.py`)

- **Choix :** les paraphrases sont regroupées par composantes connexes du graphe « similarité > 0,7 », ce qui donne 9 570 familles.
  - **Pourquoi 0,7 :** à 0,5, les paraphrases s'enchaînent en un groupe géant de 3 940 tickets ; à 0,7, le plus gros groupe fait 57 tickets et les paraphrases restent bien captées (99 % de même service).
- **Choix :** **un seul ticket par famille**, puis un échantillon de **2 000 tickets** stratifié sur le service, découpé **60 / 20 / 20** (1 200 en entraînement, 400 en validation, 400 en test), avec `random_state=42`.
  - **Pourquoi 2 000 :** un compromis entre coût et temps des appels LLM d'un côté, et nombre d'exemples par service de l'autre (consignes, annexe).
- **Règle :** les prompts se mettent au point sur `valid`. Le jeu `test` ne sert qu'une fois, à la fin, pour toutes les approches.
- **Limite :** General Inquiry n'a que 6 tickets en test et Human Resources 8. Leurs scores seront très imprécis.
- Résultat : `data/echantillon.csv`.

---

## 2026-11-19 — Schéma v0 et diagnostic sur 200 tickets de validation

### Schéma v0 et prompt (`src/llm.py`)

- 7 champs : `produit`, `type_probleme`, `nature`, `urgence_exprimee`, `ton`, `portee_impact`, `mentionne_argent`.
  - Le sujet impose produit, type de problème, ton et urgence ; les autres champs ont été ajoutés.
- **Choix :**
  - tous les champs sont des `Literal` ou des `bool`, pour obtenir des catégories propres pour le `OneHotEncoder` ;
  - chaque champ a une valeur de secours (`other`, `unknown`, `none_or_unclear`) pour ne pas forcer le modèle à inventer (TP6 §6.2) ;
  - **aucun champ ne nomme un service** : sinon le classifieur recopierait le LLM et la comparaison avec le LLM seul n'aurait plus de sens ;
  - les valeurs de `nature` reprennent les 4 valeurs de la colonne `type`, ce qui permet d'évaluer ce champ sans annotation.
- **Prompt :** un rôle, des consignes précises, le ticket entre balises `<ticket>`, une protection contre l'injection, et zero-shot, sans exemples (TP6 §5). Le few-shot est réservé à une expérience.
- **Extraction (`scripts/extraire_fiches.py`) :**
  - 5 appels en parallèle ;
  - sauvegarde après chaque ticket ;
  - reprise automatique si l'extraction est interrompue ;
  - fiches enregistrées dans `data/fiches_<version>_<split>.csv`.

### Résultats (200 premiers tickets de `valid`)

- **Fait :** 200 tickets en 42 s, 0 erreur, **0,037 $**. Environ 1 460 tokens envoyés et 77 produits par ticket.
  - Le prompt pèse plus lourd que prévu, à cause du schéma et de ses descriptions.
  - Le coût réel est d'environ **0,000185 $ par ticket**, soit environ 0,65 $ pour 3 500 appels.
- **Fait :** utilité des champs, mesurée par l'information mutuelle avec le service :

  | Champ | Info. mutuelle | Constat |
  |---|---|---|
  | `type_probleme` | 0,36 | le plus utile ; `billing_or_payment` va 5 fois sur 5 vers Billing |
  | `produit` | 0,19 | utile ; `data_system` = 36 % |
  | `nature` | 0,11 | 68 % d'accord avec la colonne `type` ; confond incident et problem, change et request |
  | `mentionne_argent` | 0,10 | rare (8 % de vrai) |
  | `portee_impact` | 0,10 | 61 % de `unknown` |
  | `urgence_exprimee` | 0,08 | presque aucun lien avec la `priority` réelle |
  | `ton` | 0,02 | **inutile** : 57 % poli, 42 % neutre, 0 frustré ou en colère (textes synthétiques lisses) |

- **Fait :** classifieurs entraînés sur ces seules 200 fiches, en validation croisée sur 5 plis :

  | Approche | Exactitude | F1 macro |
  |---|---|---|
  | baseline | 0,26 | 0,04 |
  | fiche v0 + LR | 0,18 | 0,16 |
  | TF-IDF + LR | 0,21 | 0,16 |

  → **Non concluant** : 160 tickets d'entraînement pour 10 services, c'est trop peu. Fait notable quand même : avec si peu de données, la fiche fait jeu égal avec le texte brut. C'est une piste pour l'expérience « combien d'exemples étiquetés faut-il ? ».

### Pistes pour la v1 (non appliquées)

- **`ton` :** à garder, puisque le sujet l'impose, mais son inutilité est un résultat à présenter.
- **`nature` :** préciser les définitions :
  - *problem* = la cause de fond d'incidents répétés ;
  - *change* = la modification d'un système existant ;
  - *request* = une demande d'information ou de service.
- **`portee_impact` :** à supprimer, ou à simplifier en `bool`.
- **`type_probleme` :** `how_to_or_information` (22 %) et `security_or_data_breach` (18 %) sont dispersés sur tous les services. Un découpage plus fin est à étudier.
- **Prochaine étape :** extraire les 1 200 tickets d'entraînement, entraîner sur ces fiches et évaluer sur `valid`, pour décider des champs à partir d'une mesure fiable.
