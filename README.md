# Prévision probabiliste multivariée du prix infra-journalier de l'électricité
### Projet d'approfondissement en finance (ENSAE Paris - Voie Finance, Risks and Data)

Encadrant: Jérôme Roche (EDF R&D)

Auteurs:
Camille Legrée-Hagbarth, Axel Costechareyre, Teiki Heinis, Daniel Truskinovsky

### 1. Installation des dépendances
Une fois le repo cloné, installez les bibliothèques nécessaires :

```bash
pip install -r requirements.txt
```

### 2. Configuration du fichier .env (Sécurité)
Le fichier .env contient vos accès personnels et ne sera jamais "pushé" sur GitHub.

Créez une copie du modèle `.env.example` intitulée `.env`, avec cette ligne dans votre terminal.

```bash
cp .env.example .env 
``` 


Ouvrez .env et remplissez votre clé API ENTSO-E :

```python
MY_LIB_API_KEY=votre_cle_ici
BIDDING_ZONE = "10YCB-GERMANY--8"
``` 

### 3. 2. Comment ajouter un Modèle 
Chaque modèle doit être une classe Python située dans src/models/. Respectez la structure suivante pour assurer la compatibilité.

```python
# Exemple à mettre dans src/models/mon_modele.py
import numpy as np

class MonForecaster:
    def __init__(self, **kwargs):
        # Initialisation des hyperparamètres
        self.model = None

    def fit(self, X_train, y_train):
        """Entraîne le modèle sur les données d'entraînement."""
        print("Entraînement en cours...")
        # Logique d'entraînement...
        return self

    def predict(self, X_test, n_samples=100):
        """
        Génère des scénarios probabilistes.
        Sortie : array de forme (n_samples, n_points_temporels)
        """
        # Logique de prédiction...
        # Retourne par exemple (100, 288) pour 100 scénarios sur 72h (quarts d'heure)
        return np.random.randn(n_samples, len(X_test) * 4)
```

### 4. Pipeline de test (Notebook ou Main)
Pour tester votre modèle, utilisez les outils centralisés dans src/. Voici le flux standard.

```python
import pandas as pd
from src import get_client, plot_probabilistic_forecast, flatten_time_index
from src.metrics import evaluate_all
from src.models import MonForecaster

# 1. Données
client = get_client()

# 2. Modèle
model = MonForecaster()
model.fit(X_train, y_train)
scenarios = model.predict(X_test, n_samples=500)

# 3. Visualisation
# flatten_time_index transforme l'index horaire de y_test en index quart-horaire
time_axis = flatten_time_index(y_test.index)
y_true_flat = y_test.values.flatten()

plot_probabilistic_forecast(
    y_true=y_true_flat, 
    scenarios=scenarios, 
    time_axis=time_axis,
    title="Test MonModèle"
)

# 4. Métriques
scores = evaluate_all(y_true_flat, scenarios)
print(f"Résultats du Benchmark : {scores}")
``` 
### 5. Structure du Répertoire

src/models/ : Vos classes de modèles (Fichiers .py).

src/metrics.py : Fonctions de calcul (CRPS, Energy Score, RMSE).

src/visualization.py : Fonction de plot commune.

notebooks/ : Vos recherches et analyses exploratoires.

data/raw/ : Stockage des CSV (ignorés par Git).

data/processed/ : CSV "finaux" (normalement rien à ajouter)