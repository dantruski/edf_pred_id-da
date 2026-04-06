import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, QuantileRegressor
from scipy.stats import norm
from tqdm import tqdm # Optional, but highly recommended for tracking 99 QRs
import joblib
from pathlib import Path

# EXEMPLE:
# col = ['vwa_t1', 'vwa_t2', 'vwa_t3', 'vwa_t4', 'vwa_t5', 'vwa_t6','vwa_t7', 'vwa_t8']
# vwa = pd.read_csv("data/processed/vwa.csv", index_col=0, parse_dates=True)
# vwa = vwa[['vwa_t0'] + col]         # JE LAISSE vwa_t0 DANS VWA
# input_features = pd.read_csv("data/processed/final_features1.csv", index_col=0, parse_dates=True).drop(columns=['id3', 'spread'])

# #Séparation des test et train; on garde les rows avec des NaN pour le train
# vwa_train = vwa.loc[:'2025-01-01']
# input_features_train = input_features.loc[:'2025-01-01']

# vwa_test = vwa.loc['2025-01-01':]
# input_features_test = input_features.loc['2025-01-01':]

# #on enlèves les row où il y a des NaN que ce soit pour la target (vwa) ou pour les inputs (input_features)
# combined = pd.concat([input_features_test, vwa_test], axis=1).dropna()
# input_features_test = combined.drop(columns=col)
# vwa_test = combined[['vwa_t0'] + col]


# print(f"Nombre de row pour le train set : {len(vwa_train)}")
# print(f"Nombre de row pour le test set : {len(vwa_test)}")

# forecaster = CopulaTrajectoryForecast(columns = col)
# forecaster.fit_lasso(input_features_train,vwa_train)
# forecaster.fit_quantiles(input_features_train,vwa_train)
# forecaster.fit_copula(input_features_train,vwa_train)
# forecaster.save("LQC_2024_trained.joblib")



class CopulaTrajectoryForecast:
    def __init__(self, columns = None, lasso_alpha=1.0, quantiles=None):
        """
        lasso_alpha: Regularization strength for LASSO.
        quantiles: List/array of quantiles to fit. Defaults to 1% to 99%.
        """
        self.lasso_alpha = lasso_alpha
        if quantiles is None:
            self.quantiles = np.linspace(0.01, 0.99, 99)
        else:
            self.quantiles = quantiles
            
        self.columns = columns
        self.lasso_models = {}
        self.qr_models = {}      # Format: {column_name: {quantile: model}}
        self.copula_cov = None   # Covariance matrix for the Gaussian Copula
        
    def fit_lasso(self, X, Y, max_iterations =10000):
        """1. Fit LASSO on each column of Y using X."""
        
        if self.columns ==None:
            self.columns = Y.columns
        print(f"Starting LASSO fitting for {len(self.columns)} columns...")
        
        for col in tqdm(self.columns,desc = "Fitting LASSO", unit = "column"):
            combined = pd.concat([X, Y[col]], axis=1).dropna()
            X_clean = combined.drop(columns=[col])
            y_clean = combined[col]
            
            if len(y_clean) > 0:
                model = Lasso(alpha=self.lasso_alpha, max_iter=max_iterations)
                model.fit(X_clean, y_clean)
                self.lasso_models[col] = model
            else:
                print(f"Warning: No valid data for column {col}")
            
        return self

    def fit_quantiles(self, X, Y):
        """2. Fit Quantile Regressions on the LASSO residuals."""
        if not self.lasso_models:
            raise ValueError("Fit LASSO first using fit_lasso(X, Y)")
            
        print("Fitting Quantile Regressions ...")
        
        for col in tqdm(self.columns, desc="Overall QR Progress", unit="col"):
            combined = pd.concat([X, Y[col]], axis=1).dropna()
            X_clean = combined.drop(columns=[col])
            y_clean = combined[col]
            
            self.qr_models[col] = {}
            lasso_pred = self.lasso_models[col].predict(X_clean)
            X_qr_features = lasso_pred.reshape(-1, 1)
            target_price = y_clean.values
            
            for q in tqdm(self.quantiles, desc=f"Quantiles for {col}"):
                qr = QuantileRegressor(quantile=q, alpha=0.0, solver='highs')
                qr.fit(X_qr_features, target_price)
                self.qr_models[col][q] = qr
        
        return self

    def fit_copula(self, X, Y):
        """3. Fit a Gaussian Copula on the predicted quantile distributions."""
        if not self.qr_models:
            raise ValueError("Fit Quantiles first using fit_quantiles(X, Y)")
        
        combined = pd.concat([X, Y[self.columns]], axis=1).dropna()
        X_clean = combined.drop(columns=self.columns)
        y_clean = combined
        N = len(X_clean)
        U = pd.DataFrame(index=y_clean.index, columns=self.columns)
        
        for col in tqdm(self.columns, desc="Overall QR Progress", unit="col"):
            lasso_pred = self.lasso_models[col].predict(X_clean)
            X_qr_features = lasso_pred.reshape(-1, 1)
            actual_prices = y_clean[col].values
            
            q_preds = np.zeros((N, len(self.quantiles)))
            for j, q in enumerate(self.quantiles):
                q_preds[:, j] = self.qr_models[col][q].predict(X_qr_features)
            q_preds = np.sort(q_preds, axis=1)
            
            u_col = np.zeros(N)
            for i in range(N):
                idx = np.searchsorted(q_preds[i, :], actual_prices[i])
                u_col[i] = (idx + 0.5) / (len(self.quantiles) + 1)
                
            U[col] = u_col
        
        Z = norm.ppf(U.astype(float).clip(0.001, 0.999))
        self.copula_cov = np.cov(Z, rowvar=False)
        
        return self

    def predict(self, X_test, n_samples=100):
        """
        Outputs samples of price trajectory.
        Returns: numpy array of shape (T, nb_col, n_samples)
        """
        T = len(X_test)
        nb_col = len(self.columns)
        
        # 1. Get LASSO point forecasts first (to use as features for QR)
        # We need this for all columns to feed into the QR models
        point_forecasts = {}
        for col in self.columns:
            # We must drop NaNs for the LASSO prediction if X_test has gaps, 
            # or handle them (here we assume X_test is clean for prediction)
            point_forecasts[col] = self.lasso_models[col].predict(X_test)
        
        # 2. Generate the 99-quantile curves for each time step
        # This is essentially your 'probabilistic' forecast distribution
        all_q_preds = {}
        for col in self.columns:
            # The QR expects a 2D array of the LASSO prediction (T, 1)
            qr_features = point_forecasts[col].reshape(-1, 1)
            
            q_preds = np.zeros((T, len(self.quantiles)))
            for j, q in enumerate(self.quantiles):
                q_preds[:, j] = self.qr_models[col][q].predict(qr_features)
            
            # Sort to enforce monotonic cumulative distribution (prevent quantile crossing)
            all_q_preds[col] = np.sort(q_preds, axis=1)
        
        # 3. Sample from Copula and reconstruct trajectories
        final_scenarios = np.zeros((T, nb_col, n_samples))
        
        for i in range(T):
            # Draw n_samples from the multivariate normal copula
            # this captures the correlation between different t_periods
            Z_sample = np.random.multivariate_normal(
                mean=np.zeros(nb_col), 
                cov=self.copula_cov, 
                size=n_samples
            )
            # Convert back to Uniform[0,1] space
            U_sample = norm.cdf(Z_sample) # Shape: (n_samples, nb_col)
            
            for c_idx, col in enumerate(self.columns):
                # Get the full distribution (99 quantiles) for this specific time step
                q_curve = all_q_preds[col][i, :] 
                
                # Inverse transform sampling: 
                # Map the correlated uniform samples to the predicted price distribution
                # Note: This is the final price directly, no 'base' addition needed.
                sampled_prices = np.interp(U_sample[:, c_idx], self.quantiles, q_curve)
                
                final_scenarios[i, c_idx, :] = sampled_prices
                
        return final_scenarios
    
    def save(self, filepath):
        joblib.dump(self, filepath)
        print(f"Model successfully saved to {filepath}")
    
    @staticmethod
    def load(filepath):
        """
        Loads a model instance from a file.
        Args:
            filepath: str or Path
        Returns:
            CopulaTrajectoryForecast instance
        """
        if not Path(filepath).exists():
            raise FileNotFoundError(f"No model found at {filepath}")
        
        model = joblib.load(filepath)
        print(f"Model loaded successfully from {filepath}")
        return model