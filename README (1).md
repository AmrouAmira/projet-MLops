# 🚚 Prédiction des retards de livraison e-commerce — plateforme MLOps

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![DVC](https://img.shields.io/badge/DVC-9CF?style=for-the-badge&logo=data-version-control&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Evidently AI](https://img.shields.io/badge/Evidently_AI-FF6F61?style=for-the-badge)](https://www.evidentlyai.com/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/features/actions)

Plateforme de bout en bout pour **prédire, dès la commande, si une livraison e-commerce arrivera
en retard** par rapport à la date promise au client : données versionnées avec DVC, expériences
suivies dans MLflow, détection de dérive avec Evidently, ré-entraînement déclenché par la dérive,
promotion contrôlée du modèle (champion / challenger), API FastAPI conteneurisée et intégration
continue avec GitHub Actions.

---

## Sommaire

1. [Contexte et problématique](#-contexte-et-problématique)
2. [Démarche et idée générale](#-démarche-et-idée-générale)
3. [Dataset](#-dataset)
4. [Architecture](#️-architecture)
5. [Démarrage rapide](#-démarrage-rapide)
6. [Guide pas à pas](#-guide-pas-à-pas)
7. [Structure du dépôt](#-structure-du-dépôt)
8. [Pipelines du projet et cycle de vie du modèle](#-pipelines-du-projet-et-cycle-de-vie-du-modèle)
9. [API](#-api)
10. [Monitoring](#-monitoring)
11. [Configuration](#️-configuration)
12. [Tests et quality gates](#-tests-et-quality-gates)
13. [Limites connues](#️-limites-connues)
14. [Planning et état d'avancement](#-planning-et-état-davancement)
15. [Dépannage](#-dépannage)
16. [Auteur](#-auteur)

---

## 🎯 Contexte et problématique

Lorsqu'un client passe commande, une date de livraison lui est promise. Si le colis arrive après
cette date, le client est déçu : mauvais avis, demande de remboursement, perte de fidélité.
Aujourd'hui, la boutique découvre le retard **après** qu'il s'est produit.

> **Problématique :** comment prédire de façon fiable les retards de livraison dès la commande, et
> comment maintenir ce modèle performant dans le temps lorsque les données évoluent ?

Elle se décompose en quatre défis :

| Défi | Description | Réponse MLOps |
|---|---|---|
| **Classes déséquilibrées** | Les retards sont minoritaires (de l'ordre de 8 % des commandes, à confirmer à l'analyse exploratoire) : l'accuracy est trompeuse | Sélection par **PR-AUC**, seuil de décision explicite |
| **Coût asymétrique** | Un retard non prévenu coûte plus cher qu'une fausse alerte | Seuil choisi par **coût**, pas seulement par F1 |
| **Dérive des données** | Volumes, destinations et délais changent selon les périodes (par exemple le Black Friday 2017) | Détection avec **Evidently**, ré-entraînement déclenché |
| **Étiquettes tardives** | On ne sait si une commande est en retard qu'à la livraison, parfois des semaines après | Ré-entraînement sur les commandes **dont l'étiquette est connue**, champion / challenger |

### Ce que l'entreprise peut faire avec la prédiction

* prévenir le client à l'avance ou lui proposer une compensation ciblée ;
* changer de transporteur ou alerter un vendeur peu fiable ;
* afficher une date de livraison plus réaliste pour les commandes à risque.

---

## 💡 Démarche et idée générale

### Idée générale

1. Pour chaque commande, on calcule des **features connues au moment de l'achat** (distance
   vendeur-client, délai promis, poids, frais de port, jour et heure…).
2. Un modèle (LightGBM, XGBoost…) estime la **probabilité de retard**.
3. Une règle de décision compare cette probabilité à un **seuil** choisi pour minimiser le coût
   (retard non prévenu contre fausse alerte).
4. Un pipeline automatique surveille les nouvelles données : validation, dérive, ré-entraînement,
   comparaison au modèle en production, promotion ou rejet.
5. L'API sert le modèle « champion » et expose ses métriques.

### Démarche méthodologique (de bout en bout)

Le projet suit une démarche MLOps structurée en **cinq phases** pour passer d'un jeu de données brut
à un service prédictif fiable et maintenu dans le temps :

| Phase | Objectif | Choix méthodologiques clés |
|---|---|---|
| **1. Cadrage & préparation des données** | Construire un dataset propre, fidèle au moment de la commande | Jointure des tables Olist au niveau commande ; suppression stricte de toute information postérieure à l'achat (pas de fuite de données) ; versionnement DVC |
| **2. Analyse & découpage temporel** | Évaluer le modèle dans des conditions réalistes | Séparation chronologique **train / validation / test** (jamais aléatoire) afin d'éviter d'utiliser le futur pour prédire le passé |
| **3. Modélisation & décision métier** | Optimiser l'impact opérationnel malgré le déséquilibre (~8 % de retards) | Comparaison Baseline vs LightGBM vs XGBoost via **PR-AUC** ; calibrage du seuil de décision par fonction de coût (`COST_MISSED_LATE` vs `COST_FALSE_ALERT`) ; suivi dans MLflow |
| **4. Automatisation & Quality Gates** | Garantir qu'aucun modèle dégradé n'atteint la production | Pipeline CI/CT GitHub Actions : validation bloquante des données, détection de dérive Evidently, duel **Champion / Challenger** et test de scénario métier |
| **5. Déploiement & observabilité** | Servir les prédictions sans divergence entraînement/inférence | Prétraitement partagé (`backend/src/preprocessing.py`), API FastAPI conteneurisée (Docker), sondes `/live` & `/health`, et métriques Prometheus |

---

## 📦 Dataset

**Brazilian E-Commerce Public Dataset by Olist** (Kaggle) :
<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>

Environ 100 000 commandes anonymisées passées sur la place de marché Olist (Brésil) entre 2016 et
2018, réparties dans 9 fichiers CSV reliés par des identifiants. La licence indiquée par plusieurs
sources est **CC BY-NC-SA 4.0** (usage non commercial) : à vérifier sur la page Kaggle.

### Fichiers

| Fichier | Utilisation |
|---|---|
| `olist_orders_dataset.csv` | table centrale : statut et dates (achat, livraison réelle, livraison promise) |
| `olist_order_items_dataset.csv` | articles, vendeur, prix, frais de port, date limite d'expédition |
| `olist_customers_dataset.csv` | État et code postal du client |
| `olist_sellers_dataset.csv` | État et code postal du vendeur |
| `olist_products_dataset.csv` | poids du produit |
| `olist_geolocation_dataset.csv` | latitude et longitude par préfixe de code postal (distance) |
| `olist_order_reviews_dataset.csv` | **non utilisé** : les avis sont écrits après la livraison (fuite de données) |
| `olist_order_payments_dataset.csv`, `product_category_name_translation.csv` | non utilisés dans le MVP |

### Cible

```text
retard = 1 si order_delivered_customer_date > order_estimated_delivery_date, sinon 0
```

Seules les commandes `delivered` avec une date de livraison renseignée sont conservées.

### Features (connues à la commande)

| Famille | Features |
|---|---|
| Temps | `month`, `dayofweek`, `hour` |
| Géographie | `distance_km` (Haversine), `same_state`, `customer_state`, `seller_state` |
| Promesse | `promised_days` (date promise moins date d'achat) |
| Vendeur | `seller_margin_days` (date limite d'expédition moins date d'achat) |
| Commande | `n_items`, `n_sellers`, `price_sum`, `freight_sum`, `weight_g` |

### Pièges traités

| Risque | Parade |
|---|---|
| **Fuite de données** : dates de livraison réelle, d'expédition au transporteur, avis | seules les informations connues à la commande sont gardées |
| **Doublons après jointure** : une commande a plusieurs articles | agrégation par commande |
| **Découpage aléatoire trop optimiste** | train / validation / test **dans l'ordre du temps** |
| Valeurs manquantes (commandes annulées ou non livrées) | filtre sur `delivered` |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Data ["Données (DVC)"]
        D1[(olist_delay.csv<br/>référence)]
        D2[(new_data.csv<br/>commandes récentes)]
    end

    subgraph ML ["Pipeline ML (GitHub Actions)"]
        V[Validation<br/>bloquante] --> DR{Dérive Evidently<br/>> seuil ?}
        DR -- oui --> T[Entraînement<br/>LightGBM, XGBoost, ...]
        T --> CC{Challenger bat<br/>le champion ?}
        CC --> ST[Test de scénario<br/>≥ N retards détectés]
        DR -- non --> P[Publication<br/>de la dérive]
        ST --> P
    end

    subgraph Reg ["MLflow"]
        R[(Registre<br/>alias champion)]
    end

    subgraph Serve ["Docker Compose"]
        API[FastAPI<br/>/predict /metrics]
    end

    D1 & D2 --> V
    T --> R
    CC -- promu --> R
    R --> API
    P -->|POST /update-drift-metrics| API
```

### Vue d'ensemble des flux

Trois flux structurent l'architecture :

* **Données → modèle** : la dérive déclenche l'entraînement, mais un nouveau modèle n'est promu que
  s'il bat le champion, puis seulement s'il passe le test de scénario.
* **Modèle → production** : l'API charge le modèle portant l'alias `champion` dans le registre
  MLflow, pas un fichier local arbitraire.
* **Production → supervision** : l'API expose ses métriques ; la dérive publiée par le pipeline est
  visible via l'API.

### Enchaînement global (initialisation puis boucle continue)

```mermaid
flowchart TD
    A["1. Données brutes Kaggle<br/>(9 CSV Olist)"] --> B["2. build_dataset.py<br/>Jointure, cible retard, anti-fuite"]
    B --> C["3. Versionnement DVC<br/>data/processed/olist_delay.csv.dvc"]
    C --> D["4. Notebooks 01 → 04<br/>EDA, split temporel, LightGBM/XGBoost,<br/>seuil par coût, MLflow champion"]
    D --> E["5. API FastAPI (Docker)<br/>Chargement du champion + preprocessing.py"]
    E --> F["6. Nouvelles commandes<br/>(simulate_new_data.py)"]
    F --> G["7. Pipeline GitHub Actions<br/>Validation → Evidently → Ré-entraînement<br/>→ Champion/Challenger → Test scénario"]
    G -- "nouveau champion promu" --> E
```

---

## 🚀 Démarrage rapide

```bash
git clone https://github.com/<user>/<repo>.git && cd <repo>
python3.12 -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

1. Télécharger le dataset sur Kaggle et placer les 9 CSV dans `data/raws/`.
2. Construire le tableau d'entraînement (une ligne par commande) :

```bash
python build_dataset.py            # écrit data/processed/olist_delay.csv
```

3. Lancer les notebooks `01` → `04`, puis démarrer l'API :

```bash
docker compose up -d --build       # http://localhost:8000/docs
```

---

## 📘 Guide pas à pas

### 1. Outils

| Outil | Version | Utilisé pour |
|---|---|---|
| Git | récente | versionnement du code |
| Python | 3.12 (3.11 accepté) | notebooks, pipeline, API, tests |
| Docker + Docker Compose v2 | récente | exécution de l'API |
| Compte Kaggle | — | téléchargement du dataset |
| Compte DagsHub (facultatif) | — | remote DVC et serveur MLflow distants |

> macOS : LightGBM et XGBoost ont besoin d'OpenMP → `brew install libomp`.

### 2. Environnement Python

```bash
python3.12 -m venv .venv
source .venv/bin/activate                  # Windows : .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import lightgbm, xgboost, mlflow, evidently; print('OK')"
```

### 3. Configuration

Créer le fichier `.env` local (jamais commité dans Git) pour paramétrer MLflow et, si besoin, les
accès distants DagsHub :

```bash
cp .env.example .env
```

| Variable | Rôle |
|---|---|
| `MLFLOW_TRACKING_URI` | vide = MLflow local (`mlflow.db` + `mlruns/`) ; sinon URL du serveur |
| `DAGSHUB_USER`, `DAGSHUB_TOKEN` | uniquement si DVC et MLflow sont distants |

Le fichier `.env` n'est **jamais commité**.

### 4. Données et versionnement DVC

Cette étape télécharge le jeu de données Kaggle, exécute `build_dataset.py` pour produire le tableau
analytique propre (`data/processed/olist_delay.csv`), puis place ce fichier sous contrôle **DVC**
afin de conserver un historique léger dans Git (seul le pointeur `.dvc` est commité) :

```bash
pip install kaggle                         # jeton : Kaggle > Settings > API > Create New Token
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raws --unzip
python build_dataset.py
dvc init                                   # une seule fois
dvc add data/processed/olist_delay.csv
git add data/processed/olist_delay.csv.dvc data/processed/.gitignore && git commit -m "données : version initiale"
```

Les CSV bruts et le tableau final ne sont **pas** commités dans Git : seul le pointeur `.dvc` l'est.
Si un remote DagsHub est configuré, pousser les données avec `dvc push` avant `git push`.

### 5. Exploration, modélisation et registre (Notebooks)

Les notebooks formalisent la démarche data science avant l'automatisation. Ils doivent être
exécutés dans l'ordre :

| Notebook | Rôle |
|---|---|
| `01_eda` | volumes par mois, taux de retard par État et par distance, valeurs manquantes |
| `02_preprocessing` | découpage **temporel** train / validation / test, encodage des États, sauvegarde du préprocesseur |
| `03_modeling` | baseline, LightGBM, XGBoost ; sélection par **PR-AUC** sur la validation ; seuil de décision par coût ; un run MLflow par modèle |
| `04_mlflow_registry` | enregistrement du meilleur run, alias `champion`, export du modèle servi |

### 6. API en local

Une fois le modèle exporté dans `artifacts/model` (via le notebook `04` ou le pipeline), démarrer
le service de prédiction :

```bash
docker compose up -d --build
docker compose ps                          # « api » doit passer à healthy
docker compose logs -f api
docker compose down
```

Sans Docker : `uvicorn backend.src.api:app --reload --port 8000`.
Vérifier ensuite `GET /health` (`200 OK`) et tester `POST /predict` via <http://localhost:8000/docs>.

### 7. Simulation de dérive et boucle de ré-entraînement

Pour démontrer le comportement du pipeline MLOps face à de nouvelles données :

```bash
python pipeline/simulate_new_data.py       # génère data/processed/new_data.csv (commandes récentes)
python pipeline/validate_data.py           # vérifie schéma, types, bornes et États
python pipeline/drift_detection.py         # évalue la dérive Evidently (score + rapport)
```

Si la dérive dépasse `DRIFT_THRESHOLD`, lancer le ré-entraînement et l'arbitrage :

```bash
python pipeline/train_model.py
python pipeline/register_best_model.py
pytest test/test_delay_scenario.py
```

---

## 📁 Structure du dépôt

```text
.
├── build_dataset.py               # jointure des 9 CSV -> une ligne par commande, cible « retard »
├── backend/
│   ├── src/api.py                 # API FastAPI : prédiction, sondes, métriques, dérive
│   ├── src/preprocessing.py       # features et encodage, partagés entraînement / API
│   ├── Dockerfile                 # multi-stage, utilisateur non-root, HEALTHCHECK
│   └── requirements.txt           # dépendances de service
├── pipeline/
│   ├── validate_data.py           # validation bloquante des nouvelles données
│   ├── drift_detection.py         # dérive Evidently
│   ├── train_model.py             # entraînement, sélection sur validation (PR-AUC)
│   ├── register_best_model.py     # champion / challenger, registre MLflow
│   ├── publish_drift.py           # publication de la dérive vers l'API
│   └── simulate_new_data.py       # rejoue les commandes récentes (démonstration)
├── notebooks/                     # 01 EDA → 02 préprocessing → 03 modélisation → 04 registre
├── test/                          # tests pytest et test de scénario
├── .github/workflows/             # pipeline ML et construction de l'image
├── data/                          # raws/ et processed/ (versionnés par DVC, jamais par Git)
├── docker-compose.yml
├── requirements.txt               # dépendances de développement et d'entraînement
└── .env.example                   # modèle du fichier de secrets local
```

---

## 🔁 Pipelines du projet et cycle de vie du modèle

Le projet s'articule autour de **quatre pipelines complémentaires** couvrant l'ensemble du cycle de
vie MLOps : préparation des données, entraînement initial, boucle automatisée CI/CT et inférence.

### 1. Pipeline de préparation des données (`build_dataset.py`)

Transforme les 9 fichiers relationnels Olist en un jeu tabulaire propre (une ligne = une commande) :

1. **Filtrage** : conservation uniquement des commandes au statut `delivered` disposant des dates de
   livraison réelle et promise.
2. **Calcul de la cible** : `retard = 1` si `order_delivered_customer_date > order_estimated_delivery_date`,
   sinon `0`.
3. **Agrégation par commande** : regroupement des articles (`n_items`, `n_sellers`, `price_sum`,
   `freight_sum`, `weight_g`) pour éviter les doublons après jointure.
4. **Feature engineering sans fuite** : calcul des variables connues à l'instant t₀ de l'achat
   (délai promis `promised_days`, marge vendeur `seller_margin_days`, distance Haversine `distance_km`,
   `same_state`, composantes temporelles).
5. **Sortie** : écriture de `data/processed/olist_delay.csv`, puis versionnement via DVC.

### 2. Pipeline d'entraînement et de sélection (Notebooks `01`–`04` & `train_model.py`)

1. **Découpage temporel strict** : séparation chronologique en `train`, `validation` et `test` pour
   reproduire les conditions réelles de mise en production.
2. **Prétraitement reproductible** : encodage et mise à l'échelle via `backend/src/preprocessing.py`
   (ajusté uniquement sur le `train`).
3. **Compétition multi-modèles** : entraînement d'une baseline puis de modèles de gradient boosting
   (`LightGBM`, `XGBoost`, et `RandomForest` dans le pipeline automatisé), tous tracés dans MLflow.
4. **Sélection par PR-AUC** : classement des modèles sur le jeu de validation selon la courbe
   Précision-Rappel (adaptée aux classes déséquilibrées).
5. **Optimisation du seuil & enregistrement** : choix du seuil minimisant le coût métier sur la
   validation, puis promotion dans le registre MLflow sous l'alias `champion` et export dans
   `artifacts/model/` (`model.pkl` + `metadata.json`).

### 3. Pipeline automatisé CI / CT (GitHub Actions)

* **Volet CI (à chaque commit / pull request)** : exécution des tests unitaires et de contrat
  (`pytest test/`) ainsi que construction de l'image Docker.
* **Volet CT — Ré-entraînement continu (sur arrivée de nouvelles données / planification)** :

| # | Étape | Script / Commande | Condition | Bloquante | Rôle dans la démarche |
|---|---|---|---|---|---|
| 1 | Récupération du code et des données | `dvc pull` | toujours | oui | Synchronise la dernière version de référence (`olist_delay.csv`) et le lot récent (`new_data.csv`) |
| 2 | **Validation des données** | `pipeline/validate_data.py` | toujours | **oui** | Contrôle le schéma, les types, l'absence de nulls critiques, les bornes, la taille minimale (`MIN_NEW_ROWS`) et les États connus |
| 3 | **Détection de dérive** | `pipeline/drift_detection.py` | toujours | — | Analyse Evidently sur `distance_km`, `promised_days`, `freight_sum`, `weight_g`, `customer_state`, `month` |
| 4 | **Entraînement conditionnel** | `pipeline/train_model.py` | dérive > `DRIFT_THRESHOLD` | oui | Ré-entraîne LightGBM, XGBoost et RandomForest sur les données à jour et recalcule le seuil optimal |
| 5 | **Arbitrage Champion / Challenger** | `pipeline/register_best_model.py` | dérive | oui | Compare le meilleur nouveau run (`val_pr_auc`) au champion actuel et écrit `artifacts/promotion.json` |
| 6 | **Quality Gate métier** | `test/test_delay_scenario.py` | dérive | **oui** | Vérifie que le challenger détecte au moins `MIN_DETECTED` retards sur un jeu fixe critique avant promotion |
| 7 | **Publication de la dérive** | `pipeline/publish_drift.py` | toujours | oui | Envoie le score et l'état de dérive à l'API via `POST /update-drift-metrics` |

### 4. Pipeline d'inférence en production (FastAPI)

Lorsqu'une requête arrive sur `POST /predict` :

1. Validation automatique des champs d'entrée par **Pydantic**.
2. Transformation des variables brutes via `backend/src/preprocessing.py` (garantit l'absence de
   *training-serving skew*).
3. Calcul de la probabilité de retard `p` (entre 0 et 1) par le modèle `champion` chargé au démarrage.
4. Décision binaire (`1` = retard, `0` = à l'heure) selon le seuil résolu (`DECISION_THRESHOLD` > `metadata.json` > `0.5`).
5. Mise à jour des compteurs et histogrammes Prometheus (`/metrics`).

### Champion / challenger

* Le **challenger** est le meilleur run du lot d'entraînement courant selon `val_pr_auc`.
* Le **champion** est la version du modèle enregistré portant l'alias `champion`.
* Le challenger n'est promu que si `val_pr_auc(challenger) > val_pr_auc(champion) + MIN_IMPROVEMENT`.
  Sinon le champion reste en place.
* La décision et sa raison sont écrites dans `artifacts/promotion.json`, archivé par le workflow.

### Règle de décision (seuil par coût)

Le seuil `t` est choisi sur la **validation** pour minimiser :

```text
coût(t) = COST_MISSED_LATE × (retards non détectés) + COST_FALSE_ALERT × (fausses alertes)
```

Les deux coûts sont des **hypothèses métier** (valeurs par défaut dans la configuration) à ajuster
selon l'entreprise. Ordre de priorité du seuil appliqué par l'API :
`DECISION_THRESHOLD` (variable d'environnement) › `threshold` de `metadata.json` › `0,5`.

### Étiquettes tardives

Le label d'une commande n'est connu qu'à sa livraison. Le ré-entraînement n'utilise donc que les
commandes **livrées avant la date de coupure** du lot ; les commandes encore en transit sont
exclues, pour ne pas fabriquer de fausses étiquettes.

---

## 📡 API

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/live` | sonde de vie : le processus répond |
| `GET` | `/health` | sonde de disponibilité : **503** tant que le modèle n'est pas chargé |
| `GET` | `/model-info` | modèle servi : nom, version du registre, run MLflow, seuil |
| `POST` | `/predict` | une commande ou une liste ; renvoie `predictions`, `probabilities`, `threshold` |
| `GET` | `/metrics` | métriques au format Prometheus |
| `GET` | `/drift-status` | dernière dérive publiée |
| `POST` | `/update-drift-metrics` 🔒 | réservé au pipeline (jeton si `API_ADMIN_TOKEN` est défini) |

Exemple :

```bash
curl -s -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "customer_state": "RJ", "seller_state": "SP", "same_state": 0, "distance_km": 430.5,
  "promised_days": 18.0, "seller_margin_days": 3.0, "n_items": 2, "n_sellers": 1,
  "price_sum": 129.9, "freight_sum": 24.3, "weight_g": 1800, "month": 11, "dayofweek": 4, "hour": 21}'
# réponse : {"predictions": [0 ou 1], "probabilities": [p], "threshold": <seuil appliqué>, "count": 1}
```

Documentation interactive : <http://localhost:8000/docs>.

---

## 📈 Monitoring

| Métrique | Type | Signification |
|---|---|---|
| `delay_predictions_total{result}` | Counter | prédictions `late` / `on_time` |
| `delay_rate_current` | Gauge | taux de retards prédits sur les 1 000 dernières prédictions |
| `delay_prediction_latency_seconds` | Histogram | latence de `/predict` |
| `delay_decision_threshold` | Gauge | seuil de décision appliqué |
| `delay_model_loaded`, `delay_model_version_info` | Gauge | état et version du modèle servi |
| `delay_drift_score`, `delay_drift_detected` | Gauge | dernière dérive publiée par le pipeline |

Alertes prévues (Prometheus, **optionnel**) : taux de retards prédits anormalement élevé, dérive
détectée, latence p99 élevée, dernier build du pipeline en échec.

---

## ⚙️ Configuration

| Variable | Où | Rôle | Défaut |
|---|---|---|---|
| `MODEL_REGISTRY_DIR` | API | dossier du modèle exporté et de `metadata.json` | `artifacts/model` |
| `DECISION_THRESHOLD` | API, test de scénario | force le seuil de décision | seuil de `metadata.json`, sinon `0.5` |
| `COST_MISSED_LATE` | entraînement | coût d'un retard non détecté | `5` (hypothèse) |
| `COST_FALSE_ALERT` | entraînement | coût d'une fausse alerte | `1` (hypothèse) |
| `DRIFT_THRESHOLD` | pipeline | part de features dérivées déclenchant l'entraînement | `0.3` |
| `MIN_IMPROVEMENT` | champion / challenger | marge de PR-AUC exigée | `0.0` |
| `MIN_DETECTED` | test de scénario | retards détectés minimaux sur le jeu fixe | à fixer après l'EDA |
| `MIN_NEW_ROWS` | validation | taille minimale de `new_data.csv` | `1000` |
| `API_ADMIN_TOKEN` | API, pipeline | jeton des endpoints d'écriture | désactivé |
| `MLFLOW_TRACKING_URI` | notebooks, pipeline | serveur MLflow | SQLite local si vide |

---

## ✅ Tests et quality gates

```bash
pytest test/
```

| Fichier | Ce qu'il vérifie |
|---|---|
| `test/test_api_mock.py` | endpoints, seuil de décision, `/health` en 503 sans modèle, jeton |
| `test/test_pipeline_scripts.py` | règle champion / challenger, validation des données |
| `test/test_delay_scenario.py` | jeu fixe de commandes à risque : **échoue sous `MIN_DETECTED` détections** |

Le workflow GitHub Actions lance les tests à chaque commit et bloque la promotion si un gate échoue.

---

## ⚠️ Limites connues

* **Un seul pays, une seule période** (Brésil, 2016-2018) : le modèle ne se généralise pas tel quel à
  un autre contexte logistique.
* **Dérive limitée à environ deux ans** avec un événement marqué (Black Friday 2017) : la démonstration
  est réelle mais courte.
* **Les coûts de décision sont des hypothèses** : sans données financières réelles, le seuil par coût
  illustre la méthode plus qu'il ne chiffre une économie.
* **L'historique du vendeur** (taux de retard passé) n'est exploitable que s'il est calculé
  uniquement sur des commandes antérieures à celle prédite, sous peine de fuite de données.
* **Le ré-entraînement dépend du retour d'étiquettes** : une commande n'est utilisable qu'une fois livrée.
* **Rejeu, pas production** : les nouvelles données sont rejouées depuis l'historique ; il n'y a ni
  trafic réel ni latence réelle.
* **Licence non commerciale** du dataset : le projet est pédagogique.

---

## 🗓️ Planning et état d'avancement

Périmètre MVP prévu pour **un mois** (≈ 10 h par semaine). Jenkins, Kubernetes et Prometheus sont
volontairement laissés en perspectives.

| Semaine | Contenu | État |
|---|---|---|
| 1 | Données : jointure des tables, cible, features, découpage temporel, DVC, notebooks 01-02 | ☐ |
| 2 | Modélisation : baseline, LightGBM, XGBoost, PR-AUC, seuil par coût, MLflow, registre, notebooks 03-04 | ☐ |
| 3 | Pipeline : validation, dérive Evidently, champion / challenger, test de scénario, GitHub Actions | ☐ |
| 4 | API FastAPI, Docker Compose, tests pytest, démonstration de dérive, finition du README | ☐ |

`build_dataset.py` (jointure et construction de la cible) est disponible ; le reste est à réaliser.

### Perspectives

Déploiement Kubernetes, supervision Prometheus et Alertmanager, interface web, historique du vendeur
sans fuite, comparaison avec un modèle de régression du délai (en jours) au lieu d'une classification.

---

## 🔧 Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `SyntaxError` dans `build_dataset.py` | caractères perdus au copier-coller (`>`, guillemets, `/`) | télécharger le fichier au lieu de le copier |
| `FileNotFoundError ... olist_orders_dataset.csv` | CSV absents de `data/raws/` | placer les 9 fichiers ou passer le dossier en argument |
| `/health` renvoie `503` | modèle absent ou non chargé | vérifier `docker compose logs api` et `MODEL_REGISTRY_DIR` |
| `dvc pull` : `does not exist as an output` | aucune version des données n'a encore été poussée | exécuter l'étape 4 puis `dvc push` |
| `Library not loaded: libomp.dylib` | OpenMP absent (macOS) | `brew install libomp` |
| Erreur `401` ou `403` avec DVC ou MLflow | identifiants ou droits | vérifier `.env` et `dvc remote modify --local` |

---

## 📝 Auteur

**Amrou Amira** — ENET'Com, projet MLOps.

Données : Olist, *Brazilian E-Commerce Public Dataset by Olist*, Kaggle.
