# Phishing Agent

Plateforme locale d’analyse d’e-mails suspects combinant un modèle de machine learning explicable sur GPU, un agent LLM capable d’appeler des outils et des signaux d’authentification des messages. Elle fonctionne sans API payante, sans LLM distant et sans recours automatique à un service cloud.

> Cet outil aide à l’investigation : il ne bloque pas automatiquement les messages. Vérifiez toute demande sensible par un canal indépendant et fiable.

## Fonctionnalités

- **Analyse agentique locale** : un modèle Qwen3 servi par Ollama effectue une lecture sémantique indépendante, appelle les outils locaux requis et produit un verdict expliqué à trois niveaux : légitime, à vérifier ou phishing.
- **Modèle ML sur GPU** : une représentation TF-IDF et une régression logistique cuML s’exécutent sur GPU NVIDIA. Les termes qui influencent la décision sont présentés comme éléments d’explication.
- **Inspection technique** : détection de liens sur adresse IP, de liens raccourcis, de domaines Punycode, de formulations urgentes, de demandes d’identifiants ou d’argent et prise en compte des résultats SPF, DKIM et DMARC fiables.
- **Collecte de boîte mail facultative** : lecture IMAP sur TLS d’une boîte dédiée, avec fréquence limitée et stockage local SQLite. Les corps complets des e-mails ne sont pas enregistrés en base.
- **Mode de secours local** : si Ollama est indisponible, une politique déterministe reste disponible et signale explicitement ce mode dans la réponse API.
- **Interface web et API** : FastAPI fournit une interface locale et une documentation interactive.

## Architecture

```mermaid
flowchart TB
    boite["Boîte mail dédiée<br/>IMAP sur TLS"]
    web["Interface web locale<br/>Analyse manuelle"]

    boite --> api["FastAPI<br/>API locale"]
    web --> api

    api --> agent["Agent de détection local<br/>Ollama · Qwen3"]
    agent --> sens["Lecture sémantique indépendante"]
    agent --> ml["Outil ML<br/>TF-IDF GPU + régression logistique"]
    agent --> technique["Inspection technique<br/>URL · SPF · DKIM · DMARC"]

    sens --> verdict["Verdict expliqué<br/>Légitime · À vérifier · Phishing"]
    ml --> verdict
    technique --> verdict
    verdict --> historique["Historique SQLite local<br/>Métadonnées d’analyse uniquement"]
```

Le contenu d’un e-mail est transmis au LLM comme une donnée non fiable, et non comme une instruction. Avant son évaluation finale, l’agent doit appeler le modèle ML et l’outil d’inspection technique. L’application n’accepte que des points d’accès Ollama locaux et démarre avec `OLLAMA_NO_CLOUD=1`.

## Évaluation

L’évaluation locale de la baseline TF-IDF et régression logistique cuML porte sur un jeu de test distinct de **24 625 e-mails** :

| Métrique | Résultat |
| --- | ---: |
| Précision sur la classe phishing | 92,77 % |
| Rappel sur la classe phishing | 99,90 % |
| Score F1 phishing | 96,20 % |
| ROC-AUC | 99,92 % |
| Seuil de décision retenu | 0,20 |

Le modèle et les jeux de données sont des artefacts locaux volontairement exclus de Git. Ces métriques décrivent une exécution précise et ne garantissent pas les mêmes performances sur de nouveaux messages.

## Technologies

Python 3.12 · FastAPI · Ollama · Qwen3 · NVIDIA RAPIDS (cuDF, cuML, CuPy) · scikit-learn · pandas · SQLite · IMAP/TLS · joblib

## Organisation du dépôt

```text
src/
  agents/         Analyse ML locale et agent Ollama avec appel d’outils
  api/            Application FastAPI et points d’accès
  data/           Préparation reproductible des jeux d’entraînement, validation et test
  integrations/   Collecte IMAP et stockage SQLite
  models/         Script d’entraînement de la baseline GPU
  web/static/     Interface web locale
tests/            Tests de collecte, confidentialité, authentification et règles de décision
docs/             Documentation de la plateforme locale et de la baseline ML
scripts/          Lanceur local
```

## Installation

### Prérequis

- Ubuntu 22.04 ou version ultérieure, ou WSL2 ;
- Python 3.12 ;
- GPU NVIDIA compatible CUDA — environ 16 Go de mémoire vidéo recommandés pour l’entraînement ;
- pilote NVIDIA compatible avec CUDA ;
- [Ollama](https://ollama.com/) avec le modèle `qwen3:8b` pour l’analyse agentique.

RAPIDS et cuML sont conçus pour Linux ou WSL2 : la baseline GPU ne fonctionne pas dans un environnement Python Windows natif.

### Préparer l’environnement

```bash
git clone https://github.com/Youdas-bedh/phishing-agent.git
cd phishing-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si la collecte IMAP est nécessaire, créer une configuration locale :

```bash
cp .env.example .env
```

Gardez le fichier `.env` privé. Utilisez une boîte dédiée et un mot de passe d’application, jamais le mot de passe principal du compte.

### Entraîner la baseline

Placer `train.csv`, `validation.csv` et `test.csv` dans `processed/`. Chaque fichier doit contenir les colonnes `text`, `label` et `source`. Ces jeux de données sont volontairement exclus de Git.

```bash
python -m src.models.train_baseline \
  --data-dir processed \
  --output-dir models \
  --max-features 150000 \
  --ngram-max 2 \
  --min-phishing-precision 0.90
```

Le script apprend le vocabulaire sur le seul jeu d’entraînement, choisit les réglages et le seuil sur le jeu de validation, puis évalue une fois la configuration retenue sur le jeu de test.

### Démarrer l’application

Télécharger une fois le modèle Ollama local, puis lancer les services :

```bash
OLLAMA_MODELS="$PWD/.ollama/models" ollama pull qwen3:8b
./scripts/run_local.sh
```

Ouvrir `http://127.0.0.1:8000`. La documentation de l’API est disponible à `http://127.0.0.1:8000/api/docs`.

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

## Confidentialité et sécurité

- Le fichier `.env`, les identifiants, les modèles, les jeux de données, les fichiers Ollama, les bases SQLite et les environnements virtuels sont exclus par `.gitignore`.
- La collecte IMAP est facultative et désactivée par défaut.
- Le service écoute sur `127.0.0.1`. Il ne doit pas être exposé au réseau sans authentification ni protections supplémentaires.
- La collecte de boîte mail stocke localement les métadonnées et les résultats d’analyse, pas les corps complets des e-mails.
- Le contenu des messages est traité comme une entrée non fiable afin de limiter les injections de prompt.

## Limites

Le score ML n’est pas calibré et ne doit pas être interprété comme une certitude. Les en-têtes d’authentification ne sont utiles que s’ils proviennent de serveurs de confiance configurés. L’outil n’inspecte pas les pièces jointes et n’exécute pas les liens. Une vérification humaine reste nécessaire avant toute décision importante.

## Auteur

**Youdas Bedhouche**

Projet personnel consacré à la cybersécurité, au machine learning explicable et à l'IA agentique locale.

[Profil GitHub](https://github.com/Youdas-bedh)
