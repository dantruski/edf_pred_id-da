import numpy as np
import pandas as pd

# Définit une classe NaiveForecast qui implémente les forecast Naif de "Ensemble Forecasting for Intraday Electricity Prices: Simulating Trajectories" qui est un bootstrap
# des trajectoires de prix pour des produit de même heures sur les D dernier jours.
# Exemple d'utilisation
#
# N_sample =500
# vwa = pd.readcsv("vwa.csv", index_col=0, parse_dates=True)
#  -> vwa un pd avec un index de type datetime et dont les colones sont vwa_t0 , etc., vwa_tn
# forecaster = NaiveForecast(D = 365)
# vwa_train, vwa_test = vwa.loc[:'2025-01-01'],vwa.loc['2025-01-01':]
# forecaster.fit(vwa)
# forecast = forecaster.predict(vwa_test.dropna(), n_samples = N_sample)
#  -> forecast de shape (N_sample, len(df1.loc['2025-01-01':].dropna().values), 9)
# 

class NaiveForecast:
    def __init__(self, D=365, **kwargs):
        self.D = np.timedelta64(D, 'D')
        self.history_dates = None
        self.history_dif = None

    def fit(self, vwa_t0,Y):
        """
        history: pd.DataFrame avec colonnes vwa_t0...vwa_tn
        """
        # On calcule les différences (n_rows, n_cols - 1)
        # On convertit en numpy et on nettoie les NaNs immédiatement
        history = pd.concat([vwa_t0,Y],axis=1)
        h_values = history.values
        self.history_dates = history.index.to_numpy()
        
        # Calcul des diffs et suppression des lignes avec NaNs
        diffs = np.diff(h_values, axis=1)
        mask_clean = ~np.isnan(diffs).any(axis=1)
        
        self.history_dif = diffs[mask_clean]
        self.history_dates = self.history_dates[mask_clean]
        return self

    def _get_sampled_diffs(self, t, n_samples):
        """Méthode auxiliaire pour échantillonner les diffs pour un instant t."""
        target_hour = t.astype('datetime64[h]').astype(int) % 24
        start = t - self.D
        end = t - np.timedelta64(1, 'D')
        
        # Sélection des données dans la fenêtre
        mask = (self.history_dates >= start) & (self.history_dates <= end)
        current = self.history_dif[mask]

        #sélectionne uniquement les produit même heure
        mask = (self.history_dates.astype('datetime64[h]').astype(int) % 24) == target_hour
        current = self.history_dif[mask]

        if current.shape[0] == 0:
            # Fallback si fenêtre vide : on prend toute l'histoire
            current = self.history_dif

        nb_row, nb_col = current.shape
        # Tirage aléatoire avec remise (n_samples)
        idx = np.random.randint(0, nb_row, size = n_samples)
        # Advanced indexing pour obtenir (n_samples, nb_col)
        return current[idx]

    def predict(self, X_test, n_samples=100):
        """
        Sortie : array (T, nb_col, n_samples)
        """
        test_dates = X_test.index.to_numpy()
        vwa_t0 = X_test.values[:, 0]  # Shape (T,)
        T = len(test_dates)
        nb_features = self.history_dif.shape[1] # nb_col - 1

        # 1. Échantillonnage des différences (T, n_samples, nb_features)
        # On utilise une liste de compréhension (plus rapide qu'une boucle standard)
        # mais la logique reste par point de temps pour respecter la fenêtre glissante.
        all_diffs = np.array([self._get_sampled_diffs(t, n_samples) for t in test_dates])

        # 2. Reconstruction des prix par Cumsum
        # On crée un container (T, nb_features + 1, n_samples)
        res = np.zeros((T, nb_features + 1, n_samples))
        
        # On place vwa_t0 sur la première "tranche" des colonnes
        # vwa_t0[:, None] transforme (T,) en (T, 1) pour le broadcasting
        res[:, 0, :] = vwa_t0[:, np.newaxis]
        
        # On place les différences échantillonnées dans les autres colonnes
        # On transpose all_diffs de (T, n_samples, nb_feat) vers (T, nb_feat, n_samples)
        res[:, 1:, :] = all_diffs.transpose(0, 2, 1)

        # 3. Cumsum le long de l'axe des colonnes (axis=1)
        # vwa_t1 = vwa_t0 + diff1, vwa_t2 = vwa_t1 + diff2, etc.
        final_scenarios = np.cumsum(res, axis=1)

        return final_scenarios[:,1:,:]