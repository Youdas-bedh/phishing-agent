# Baseline ML GPU pour la détection de phishing

## 1. Objectif de cette phase

Cette phase entraîne un classifieur supervisé binaire capable d'estimer si le
texte d'un email est légitime ou frauduleux :

- `label = 0` : email légitime ;
- `label = 1` : email de phishing.

Le modèle n'est pas un Transformer et ne comprend pas le texte comme un grand
modèle de langage. Il apprend des associations statistiques entre des mots ou
des groupes de mots et la classe phishing.

Le modèle entraîné sera une **régression logistique linéaire alimentée par des
variables TF-IDF**. Le calcul GPU sera assuré par NVIDIA RAPIDS, principalement
avec `cuDF`, `CuPy` et `cuML`.

## 2. Pipeline prévu

```text
CSV train
    |
    v
cuDF
Chargement et manipulation des données sur GPU
    |
    v
cuML TfidfVectorizer
Conversion des emails en matrice numérique creuse sur GPU
    |
    v
cuML LogisticRegression
Apprentissage d'un classifieur linéaire binaire sur GPU
    |
    v
CSV validation
Comparaison des hyperparamètres et du seuil de décision
    |
    v
Sélection du meilleur réglage
Priorité au recall de la classe phishing, avec contrôle de la précision
    |
    v
CSV test
Évaluation finale effectuée une seule fois
    |
    +---> modèle sérialisé
    +---> métriques JSON
```

## 3. Ce que nous allons réellement entraîner

Le seul modèle prédictif entraîné est une **régression logistique**. TF-IDF
n'est pas un modèle de classification : c'est une méthode de représentation du
texte. Le pipeline contient donc deux composants qui apprennent des paramètres :

1. Le vectoriseur TF-IDF apprend le vocabulaire et la fréquence documentaire
   de chaque terme à partir de `train.csv`.
2. La régression logistique apprend un poids pour chaque variable TF-IDF et un
   biais global.

Pour un email représenté par le vecteur `x`, le modèle calcule d'abord un score
linéaire :

```text
z = w1*x1 + w2*x2 + ... + wn*xn + b
```

`w` contient les poids appris, `x` les valeurs TF-IDF et `b` le biais. Un poids
positif élevé pousse la prédiction vers phishing. Un poids négatif élevé pousse
la prédiction vers légitime.

La fonction sigmoïde transforme ensuite ce score en probabilité :

```text
P(phishing | email) = 1 / (1 + exp(-z))
```

Avec un seuil de `0.5`, une probabilité supérieure ou égale à `0.5` produit par
défaut le label `1`. Ce seuil pourra être ajusté sur le jeu de validation pour
réduire le nombre de phishing manqués. Le jeu de test ne participera jamais au
choix du seuil.

## 4. Représentation TF-IDF

Un ordinateur ne peut pas fournir directement du texte brut à une régression
logistique. TF-IDF transforme chaque email en une ligne d'une grande matrice.
Chaque colonne correspond à un terme du vocabulaire.

### Term Frequency

La fréquence `TF(t, d)` mesure la présence du terme `t` dans le document `d`.
Une version simple correspond au nombre d'occurrences du terme dans l'email.
Une variante logarithmique peut limiter l'influence des répétitions :

```text
TF_sublinear(t, d) = 1 + log(TF(t, d))
```

### Inverse Document Frequency

`IDF` réduit le poids des mots présents dans presque tous les emails et augmente
celui des termes plus rares :

```text
IDF(t) = log((1 + N) / (1 + DF(t))) + 1
```

- `N` est le nombre d'emails d'entraînement ;
- `DF(t)` est le nombre d'emails d'entraînement contenant le terme `t` ;
- les `+1` réalisent un lissage et évitent une division par zéro.

La valeur finale est approximativement :

```text
TF-IDF(t, d) = TF(t, d) * IDF(t)
```

Chaque ligne sera ensuite normalisée avec la norme L2. Le vocabulaire et les
valeurs IDF seront appris uniquement sur `train.csv`, afin d'empêcher toute
fuite d'information depuis validation ou test.

### Unigrammes et bigrammes

Les unigrammes sont des mots isolés, comme `password` ou `invoice`. Les
bigrammes sont des suites de deux mots, comme `verify account` ou `urgent
payment`. Les bigrammes apportent du contexte, mais agrandissent fortement le
vocabulaire et la mémoire nécessaire.

Les réglages de départ raisonnables sont :

- `ngram_range=(1, 1)` puis `(1, 2)` à comparer ;
- `min_df` pour ignorer les termes extrêmement rares ;
- `max_df` pour ignorer les termes présents dans presque tous les emails ;
- `max_features` pour maîtriser la mémoire GPU ;
- `dtype=float32` pour réduire l'utilisation mémoire et accélérer le calcul.

TF-IDF produit une matrice creuse : seules les valeurs non nulles sont stockées.
C'est essentiel, car chaque email ne contient qu'une petite partie du
vocabulaire total.

## 5. Fonction de perte

La régression logistique minimise la **log-loss binaire**, aussi appelée
entropie croisée binaire. Pour un exemple de label `y` et une probabilité
prédite `p`, la perte est :

```text
loss(y, p) = -[y*log(p) + (1-y)*log(1-p)]
```

Si `y = 1`, la perte devient `-log(p)`. Le modèle est donc fortement pénalisé
s'il donne une faible probabilité à un véritable phishing. Si `y = 0`, la perte
devient `-log(1-p)`.

Cette fonction est continue et dérivable. Le solveur GPU ajuste progressivement
les poids pour réduire la perte moyenne sur les données d'entraînement.

### Régularisation L2

Une pénalité L2 est ajoutée pour limiter les poids excessifs :

```text
objectif = log-loss moyenne + lambda * somme(wj^2)
```

Cette régularisation réduit le surapprentissage, particulièrement probable avec
des dizaines de milliers de variables textuelles. Dans l'API, `C` contrôle
l'inverse de la force de régularisation :

- petit `C` : régularisation plus forte ;
- grand `C` : régularisation plus faible.

Quelques valeurs de `C`, par exemple `0.25`, `1.0` et `4.0`, seront comparées
sur validation. Il n'est pas utile de lancer une recherche immense pour une
baseline.

### Pondération des classes

Le recall phishing peut être renforcé en donnant davantage de poids aux erreurs
sur la classe `1`. Mathématiquement, chaque perte individuelle est multipliée
par un poids dépendant de la classe :

```text
objectif = moyenne(weight[y_i] * loss(y_i, p_i)) + pénalité L2
```

Une pondération équilibrée ou plusieurs poids raisonnables pour la classe `1`
seront comparés sur validation. Augmenter ce poids tend à améliorer le recall,
mais peut aussi créer plus de faux positifs.

## 6. Entraînement, validation et test

### Entraînement

`train.csv` sert à apprendre le vocabulaire, les valeurs IDF, les poids `w` et
le biais `b`. Chaque configuration candidate repart du même jeu d'entraînement
et du même état aléatoire lorsque l'algorithme en utilise un.

### Validation

`validation.csv` sert à comparer :

- les paramètres TF-IDF ;
- la valeur de régularisation `C` ;
- la pondération des classes ;
- éventuellement le seuil de décision.

Le critère principal sera le recall phishing. Pour éviter une solution qui
classe presque tout en phishing, la précision et le F1 phishing seront aussi
contrôlés. La règle exacte de sélection devra être écrite dans le code et dans
les métriques afin que l'expérience soit reproductible.

### Test

`test.csv` reste entièrement isolé jusqu'à ce que la configuration et le seuil
soient choisis. Il fournit une estimation finale impartiale des performances.
Modifier ensuite le modèle en fonction de ce résultat transformerait le test en
nouveau jeu de validation et fausserait cette estimation.

## 7. Métriques

Pour la classe phishing :

```text
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

- `TP` : phishing correctement détecté ;
- `FP` : email légitime signalé à tort ;
- `FN` : phishing manqué ;
- `TN` : email légitime correctement reconnu.

Le recall est prioritaire, car un `FN` expose l'utilisateur à un email de
phishing. La précision reste importante pour que l'application ne génère pas
trop de fausses alertes.

La matrice de confusion affichera les quatre nombres `TN`, `FP`, `FN` et `TP`.
Le ROC-AUC évaluera la capacité du modèle à classer les phishing au-dessus des
emails légitimes pour l'ensemble des seuils possibles. Il ne remplace pas le
recall au seuil retenu.

## 8. Utilisation du GPU

L'implémentation GPU prévue repose sur :

- `cuDF` pour charger et manipuler les colonnes des CSV ;
- `cuML TfidfVectorizer` pour créer la matrice TF-IDF sur GPU ;
- `cuML LogisticRegression` pour optimiser la log-loss sur GPU ;
- `CuPy` pour les tableaux et matrices creuses stockés en mémoire GPU.

La RTX 4000 Ada possède environ 20 Go de VRAM. Les 114 914 emails peuvent
néanmoins produire un vocabulaire très volumineux, surtout avec les bigrammes.
`max_features`, `min_df`, le format creux et `float32` serviront à garder la
matrice dans cette limite. Le script devra afficher l'utilisation effective du
GPU ou au moins le nom du backend, pour éviter de croire qu'un calcul CPU est
accéléré.

Le chargement initial des fichiers et certaines petites opérations de contrôle
peuvent encore solliciter le processeur. L'objectif réaliste est que les étapes
coûteuses, vectorisation et entraînement, soient exécutées sur le GPU.

## 9. Compatibilité et dépendances

Cette architecture remplace la contrainte initiale `scikit-learn uniquement`.
Elle nécessite une distribution NVIDIA RAPIDS compatible avec CUDA 13, en plus
de bibliothèques comme `pandas`, `scikit-learn` et `joblib` si elles sont
conservées pour les métriques ou les outils auxiliaires.

RAPIDS 26.08 prend en charge Python 3.12, CUDA 13 et les GPU Ada sous Linux avec
un pilote de série 580. Sous Windows, RAPIDS s'utilise via WSL2 et non comme une
bibliothèque Windows native.

Les dépendances exactes ne doivent pas être ajoutées avant d'avoir validé le
mode d'installation RAPIDS adapté à la machine. Un simple `requirements.txt`
contenant seulement `pandas`, `scikit-learn` et `joblib` ne suffit pas pour une
baseline GPU.

## 10. Sauvegarde du modèle

Le modèle sauvegardé doit contenir au minimum :

- le vocabulaire TF-IDF ;
- les valeurs IDF ;
- les paramètres du vectoriseur ;
- les poids et le biais de la régression logistique ;
- le seuil de décision choisi ;
- les versions des bibliothèques utilisées.

Un objet cuML sérialisé reste dépendant de RAPIDS et de CUDA pour son chargement
et son inférence. Cela a une conséquence pour la future API FastAPI : soit elle
utilisera elle aussi le GPU et RAPIDS, soit une étape d'export vers un format de
déploiement plus portable devra être étudiée.

Le fichier de métriques JSON contiendra les résultats de chaque candidat sur
validation, la règle de sélection, le seuil choisi et les métriques finales sur
test. Il ne contiendra aucun texte d'email.

## 11. Ce que cette baseline ne fait pas

Cette baseline n'utilise ni réseau de neurones, ni Transformer, ni embeddings
contextuels, ni PyTorch. Elle ne détecte pas directement les images, les pièces
jointes ou la réputation d'un domaine. Elle fournit un point de comparaison
rapide, explicable et solide avant les modèles plus complexes.

## 12. Références techniques

- Documentation cuML : <https://docs.rapids.ai/api/cuml/stable/>
- `TfidfVectorizer` cuML : <https://docs.rapids.ai/api/cuml/stable/api/generated/cuml.feature_extraction.text.tfidfvectorizer/>
- `LogisticRegression` cuML : <https://docs.rapids.ai/api/cuml/stable/api/generated/cuml.linear_model.logisticregression/>
- Compatibilité RAPIDS : <https://docs.rapids.ai/platform-support/>
- Installation RAPIDS : <https://docs.rapids.ai/install/>
