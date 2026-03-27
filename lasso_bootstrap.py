import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import RobustScaler
from statsmodels.robust import mad

def prepare_features(df_master, hour_target, lead=4):
    """
    Construit les 128 variables explicatives pour une heure donnée.
    Structure inspirée de la méthodologie[cite: 241, 247].
    """
    features = []
    
    # 1. ID3 historique (21 valeurs : h-4 à h-24) [cite: 242]
    for i in range(lead, 25):
        features.append(df_master['id3'].shift(i))
        
    # 2. Prix Day-Ahead (25 valeurs : h à h-24) [cite: 243]
    for i in range(25):
        features.append(df_master['da'].shift(i))
        
    # 3. Wind Forecast (25 valeurs) [cite: 245]
    for i in range(25):
        features.append(df_master['Wind_forecast'].shift(i))
        
    # 4. Load Forecast (25 valeurs) [cite: 245]
    for i in range(25):
        features.append(df_master['Load_forecast'].shift(i))
        
    # 5. Solar Forecast (Ajout spécifique pour tes données)
    for i in range(25):
        features.append(df_master['Solar_forecast'].shift(i))
        
    # 6. Valeurs réelles à h-lead et h-24 [cite: 246, 247]
    for col in ['Wind_Actual', 'Load_Actual', 'Solar_Actual', 'ID_last_VWAP']:
        features.append(df_master[col].shift(lead))
        features.append(df_master[col].shift(24))
        
    X = pd.concat(features, axis=1).dropna()
    return X

def get_lasso_point_forecast(X, Y):
    """
    Entraîne le modèle LEAR (LASSO) et retourne la prévision et les erreurs[cite: 239].
    """
    # Transformation arsinh pour stabiliser la variance [cite: 250, 913]
    X_trans = np.arcsinh(X)
    Y_trans = np.arcsinh(Y)
    
    # Normalisation robuste (Médiane & MAD) [cite: 251]
    scaler = RobustScaler().fit(X_trans)
    X_scaled = scaler.transform(X_trans)
    
    # Lasso avec validation croisée pour trouver alpha 
    model = LassoCV(cv=3, max_iter=5000).fit(X_scaled, Y_trans)
    
    # Prédiction et retour en unités réelles (sinh) [cite: 252]
    Y_hat_trans = model.predict(X_scaled)
    errors = Y - np.sinh(Y_hat_trans) # Erreurs en prix réels pour le bootstrap
    
    return np.sinh(Y_hat_trans), errors, model, scaler


def generate_bootstrap_scenarios(point_pred_target, error_matrix, n_trajectories=10000):
    """
    Génère les trajectoires probabilistes[cite: 275, 280].
    """
    # point_pred_target : la prédiction LASSO pour le jour J (Vecteur 1x10)
    # error_matrix : les erreurs des 240 derniers jours (Matrice 240x10)
    
    # Tirage aléatoire des indices de jours passés [cite: 276, 284]
    indices = np.random.choice(len(error_matrix), size=n_trajectories, replace=True)
    
    # Sélection des vecteurs d'erreurs complets (préserve la corrélation temporelle) [cite: 277]
    sampled_errors = error_matrix[indices]
    
    # Calcul des trajectoires finales [cite: 280]
    trajectories = point_pred_target + sampled_errors
    return trajectories