# Plateforme locale et agent d'analyse

## Architecture

```text
Navigateur
   |
   | HTTP local
   v
FastAPI
   |
   v
OllamaPhishingAgent (Qwen3 8B)
   |-- appelle score_email_with_ml
   |      `-- prediction cuML sur GPU
   |-- appelle inspect_email_signals
   |      `-- regles textuelles locales
   `-- decide legitimate / suspicious / phishing

Boite email dediee
   |
   | IMAP TLS, messages non lus
   v
MailboxCollector
   |-- extrait le message original .eml
   |-- appelle OllamaPhishingAgent
   `-- enregistre le resultat dans SQLite
```

Toutes les operations restent sur la machine. FastAPI est le serveur HTTP local
qui relie l'interface au code Python. Il ne s'agit pas d'une API payante et
aucune cle externe n'est requise. Le lanceur active `OLLAMA_NO_CLOUD=1` et le
code refuse une URL Ollama qui ne pointe pas vers l'ordinateur local.

## Agent local

`PhishingAnalysisAgent` charge une seule fois le bundle Joblib au demarrage.
`OllamaPhishingAgent` pilote ensuite une boucle agentique avec Qwen3 8B. Le LLM
commence par une lecture semantique sans connaitre le score ML, puis doit appeler
les deux outils locaux avant de produire sa conclusion. La baseline est un outil
consultatif : Qwen3 prend le verdict final en confrontant le sens du message, les
signaux techniques et l'authentification. Les champs
`baseline_verdict` et `decision_source` rendent cette responsabilite observable
dans chaque reponse API.

Le vectoriseur transforme l'objet et le corps en TF-IDF sur GPU. Les adresses
expediteur et destinataire sont exclues du texte vectorise pour eviter les fuites
de donnees. La regression logistique produit un score non calibre : ce nombre
n'est donc pas presente comme une probabilite certaine.

En cas de panne d'Ollama, la politique de fallback utilise trois niveaux :

- sous 0,50 : probablement legitime ;
- de 0,50 a 0,90 : authenticite a verifier ;
- a partir de 0,90 : phishing probable.

Sur le jeu de test de 24 625 emails, ce fallback conserve 99,04 % de recall
pour l'ensemble `a verifier + phishing`, avec 98,70 % de precision. Seuls trois
emails legitimes sont directement declares phishing, contre 1 000 avec l'ancien
seuil binaire de 0,20. Les 164 autres faux positifs sont places dans la zone de
verification au lieu d'etre bloques avec certitude.

Un echec SPF, DKIM ou DMARC, une URL sur adresse IP ou un domaine Punycode peut
confirmer un score deja eleve. Les simples mots sensibles et les liens ordinaires
ne suffisent jamais seuls a declarer un phishing. Inversement, DKIM accompagne
de SPF ou DMARC valide peut innocenter un score intermediaire sans signal fort.

L'explication comporte deux sources distinctes :

- les termes influents calcules avec `TF-IDF x coefficient du modele` ;
- les signaux lisibles comme l'urgence, les identifiants, les demandes
  financieres et certains liens suspects.

Le LLM ne modifie jamais le score du modele mais peut contredire son avis. Le
prompt systeme traite le contenu de l'email comme une donnee non fiable afin de
limiter les attaques par injection de prompt.

Si Ollama est indisponible, la detection ML continue de fonctionner et la
reponse indique explicitement `fallback`. Aucun service distant ne prend le
relais.

## API locale

- `GET /` : interface web ;
- `GET /api/health` : etat du modele local ;
- `POST /api/analyze` : analyse d'un email ;
- `GET /api/docs` : documentation interactive FastAPI.
- `GET /api/mailbox/status` : etat du collecteur IMAP ;
- `POST /api/mailbox/sync` : synchronisation immediate ;
- `GET /api/mailbox/messages` : analyses issues de la boite ;
- `GET /api/mailbox/messages/{analysis_id}` : resultat complet conserve.

Le corps accepte au maximum 100 000 caracteres. L'inference GPU est protegee
par un verrou afin d'eviter plusieurs utilisations concurrentes du meme objet
cuML dans un seul processus.

## Donnees et confidentialite

Le serveur ne sauvegarde pas les emails analyses. L'historique visible conserve
seulement l'objet, le score, le verdict et la date dans le stockage local du
navigateur. Le bouton `Vider` supprime cet historique.

Le serveur doit rester lie a `127.0.0.1` pour un usage strictement local. Une
authentification et des limites supplementaires seraient necessaires avant de
l'exposer sur un reseau.

## Collecte IMAP

Le collecteur utilise IMAP sur TLS et un compte email dedie. Il recherche les
messages non lus, limite chaque passage a cinq emails et les marque comme lus
uniquement apres une analyse enregistree. Une cle derivee du serveur, du compte,
du dossier et de l'UID empeche une seconde analyse du meme message.

Un email joint au format `message/rfc822` ou avec l'extension `.eml` est analyse
en priorite afin de conserver l'expediteur, l'objet et les en-tetes originaux.
Sinon, le contenu textuel du transfert est utilise. Le HTML est transforme en
texte et aucun lien ni fichier joint n'est ouvert ou execute.

Les en-tetes `Authentication-Results` et `ARC-Authentication-Results` servent a
extraire les statuts SPF, DKIM et DMARC. Ces informations
n'existent pas lorsqu'un utilisateur colle uniquement le texte dans le formulaire ;
la plateforme choisit alors l'etat intermediaire plutot qu'une fausse certitude.

Seuls les resultats signes par un serveur d'authentification configure dans
`TRUSTED_AUTH_SERVERS` sont acceptes (`mx.google.com` par defaut). Un resultat
positif exige DMARC avec SPF ou DKIM valide ; un en-tete ajoute par l'expediteur
lui-meme est ignore.

SQLite conserve les metadonnees, le score et l'explication JSON dans
`state/mailbox.sqlite3`. Le corps complet n'est jamais ecrit en base. Les secrets
restent dans `.env`, fichier ignore par Git.
