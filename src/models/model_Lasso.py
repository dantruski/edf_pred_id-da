import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import QuantileRegressor
from scipy.stats import norm
from tqdm import tqdm
import joblib
from pathlib import Path


class Lasso_forecaster:
    """
    Lasso - Quantile - Copula trajectory forecaster and Lasso Bootstrap Forecaster

    Pipeline
    --------
    1. fit_lasso(X, Y)    – fits a LassoCV per target column (via MultiOutputRegressor)
    2. lasso_output(X)    – returns the LASSO point forecasts as a DataFrame
    3. fit_quantile(X, Y) – fits 99 QuantileRegressors per target using lasso_output as regressor
    4. fit_copula(X, Y)   – fits a Gaussian copula on the empirical PIT residuals
    5. predict_LQC(X, n_samples) – samples correlated trajectories  →  (T, n_target, n_samples)

    Parameters
    ----------
    scaler : bool
        If True, a RobustScaler is fitted on X during fit_lasso and applied
        automatically in every method that receives X.
    lasso_cv : int
        Number of cross-validation folds used by LassoCV.
    quantiles : array-like or None
        Quantile levels to fit. Defaults to np.linspace(0.01, 0.99, 99).
    lasso_max_iter : int
        Maximum iterations passed to LassoCV.
    """

    def __init__(self, scaler: bool = True, lasso_cv: int = 3,
                 quantiles=None, lasso_max_iter: int = 10_000):
        self.use_scaler    = scaler
        self.lasso_cv      = lasso_cv
        self.lasso_max_iter = lasso_max_iter
        self.quantiles     = np.linspace(0.01, 0.99, 99) if quantiles is None else np.asarray(quantiles)

        # Internal state (populated during fit_* calls)
        self._scaler       = RobustScaler() if scaler else None
        self._columns      = None          # target column names
        self._lasso        = None          # MultiOutputRegressor[LassoCV]
        self._qr_models    = {}            # {col: {quantile: QuantileRegressor}}
        self._copula_cov   = None          # (n_target, n_target) covariance matrix
        self._lasso_errors = None          # (n_train, n_target) in-sample residuals Y - Ŷ

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    def _transform_X(self, X: pd.DataFrame) -> np.ndarray:
        """Scale X if a scaler was requested, return a numpy array."""
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        if self._scaler is not None:
            return self._scaler.transform(X_arr)
        return X_arr

    # ------------------------------------------------------------------
    # Step 1 – LASSO
    # ------------------------------------------------------------------

    def fit_lasso(self, X: pd.DataFrame, Y: pd.DataFrame) -> "Lasso_forecaster":
        """
        Fit one LassoCV per target column using MultiOutputRegressor.

        Parameters
        ----------
        X : DataFrame (n_row, n_predictor)  – no missing values assumed
        Y : DataFrame (n_row, n_target)     – no missing values assumed
        """
        self._columns = list(Y.columns)
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)

        if self._scaler is not None:
            print("Fitting RobustScaler on X ...")
            X_arr = self._scaler.fit_transform(X_arr)

        base_estimator = LassoCV(cv=self.lasso_cv, max_iter=self.lasso_max_iter)
        self._lasso = MultiOutputRegressor(base_estimator, n_jobs=-1)

        print(f"Fitting LASSO on {len(self._columns)} target columns ...")
        self._lasso.fit(X_arr, Y.values)

        # Store in-sample residuals for bootstrap prediction
        self._lasso_errors = Y.values - self._lasso.predict(X_arr)  # (n_train, n_target)
        print("LASSO fitting done.")
        return self

    # ------------------------------------------------------------------
    # LASSO output
    # ------------------------------------------------------------------

    def lasso_output(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Return LASSO point forecasts for every target column.

        Returns
        -------
        DataFrame of shape (n_row, n_target) with self._columns as columns.
        """
        if self._lasso is None:
            raise ValueError("Call fit_lasso(X, Y) first.")

        X_arr = self._transform_X(X)
        preds = self._lasso.predict(X_arr)           # (n_row, n_target)
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(preds, index=index, columns=self._columns)

    # ------------------------------------------------------------------
    # Step 2 – Quantile regression
    # ------------------------------------------------------------------

    def fit_quantile(self, X: pd.DataFrame, Y: pd.DataFrame) -> "Lasso_forecaster":
        """
        Fit 99 QuantileRegressors per target column.
        The feature matrix for every QR is the full LASSO output (N, n_target),
        so each target's quantile model can leverage the joint point forecasts.

        Parameters
        ----------
        X : DataFrame (n_row, n_predictor)
        Y : DataFrame (n_row, n_target)
        """
        if self._lasso is None:
            raise ValueError("Call fit_lasso(X, Y) first.")

        lasso_preds = self.lasso_output(X)   # (n_row, n_target)
        X_qr = lasso_preds.values            # (n_row, n_target) – shared across all columns

        print("Fitting Quantile Regressions ...")
        for col in self._columns:
            self._qr_models[col] = {}
            y_col = Y[col].values

            for q in tqdm(self.quantiles, desc=f"  QR [{col}]", leave=False):
                qr = QuantileRegressor(quantile=q, alpha=0.0, solver="highs")
                qr.fit(X_qr, y_col)
                self._qr_models[col][q] = qr

        print("Quantile fitting done.")
        return self

    # ------------------------------------------------------------------
    # Step 3 – Gaussian copula
    # ------------------------------------------------------------------

    def fit_copula(self, X: pd.DataFrame, Y: pd.DataFrame) -> "Lasso_forecaster":
        """
        Fit a Gaussian copula on the empirical PIT (probability integral transform)
        of each target conditional on the LASSO forecast.

        Parameters
        ----------
        X : DataFrame (n_row, n_predictor)
        Y : DataFrame (n_row, n_target)
        """
        if not self._qr_models:
            raise ValueError("Call fit_quantile(X, Y) first.")

        N = len(X)
        lasso_preds = self.lasso_output(X)   # (N, n_target)
        X_qr = lasso_preds.values            # (N, n_target) – same shape as at fit time
        U = np.zeros((N, len(self._columns)))

        print("Computing PIT scores for copula ...")
        for c_idx, col in enumerate(tqdm(self._columns, desc="  Copula PIT")):
            actual = Y[col].values

            # Predict all quantile curves at once: (N, 99)
            q_matrix = np.column_stack([
                self._qr_models[col][q].predict(X_qr) for q in self.quantiles
            ])
            q_matrix = np.sort(q_matrix, axis=1)        # enforce monotonicity

            for i in range(N):
                idx = np.searchsorted(q_matrix[i], actual[i])
                U[i, c_idx] = (idx + 0.5) / (len(self.quantiles) + 1)

        Z = norm.ppf(np.clip(U, 1e-6, 1 - 1e-6))       # Gaussian space
        self._copula_cov = np.cov(Z, rowvar=False)
        print("Copula fitting done.")
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict_LQC(self, X: pd.DataFrame, n_samples: int = 100) -> np.ndarray:
        """
        Sample correlated trajectories using the fitted LQC model.

        Parameters
        ----------
        X         : DataFrame (T, n_predictor) – test inputs, no missing values assumed
        n_samples : int – number of Monte Carlo trajectories

        Returns
        -------
        np.ndarray of shape (T, n_target, n_samples)
            axis 0 → time step
            axis 1 → target column (same order as Y.columns at fit time)
            axis 2 → scenario index
        """
        if self._copula_cov is None:
            raise ValueError("Call fit_copula(X, Y) first.")

        T        = len(X)
        n_target = len(self._columns)

        # --- LASSO point forecasts → quantile curves ---
        lasso_preds = self.lasso_output(X)   # (T, n_target)
        X_qr = lasso_preds.values            # (T, n_target) – same shape as at fit time

        all_q_preds = {}                     # {col: (T, 99)}
        for col in self._columns:
            q_matrix = np.column_stack([
                self._qr_models[col][q].predict(X_qr) for q in self.quantiles
            ])
            all_q_preds[col] = np.sort(q_matrix, axis=1)

        # --- Sample from copula and invert through quantile curves ---
        scenarios = np.zeros((T, n_target, n_samples))

        for t in range(T):
            # (n_samples, n_target) correlated Gaussian draws
            Z_sample = np.random.multivariate_normal(
                mean=np.zeros(n_target),
                cov=self._copula_cov,
                size=n_samples,
            )
            U_sample = norm.cdf(Z_sample)   # → Uniform[0,1], shape (n_samples, n_target)

            for c_idx, col in enumerate(self._columns):
                q_curve = all_q_preds[col][t]   # (99,)
                scenarios[t, c_idx, :] = np.interp(
                    U_sample[:, c_idx], self.quantiles, q_curve
                )

        return scenarios

    def predict_bootstrap(self, X: pd.DataFrame, n_samples: int = 100) -> np.ndarray:
        """
        Sample trajectories by adding bootstrapped in-sample LASSO residuals
        to the point forecast.
 
        For each test row t and each sample s, a residual row is drawn at random
        (with replacement) from the n_train stored residuals and added to the
        LASSO point forecast. The residuals are drawn jointly across all target
        columns, preserving their cross-target correlation structure.
 
        Parameters
        ----------
        X         : DataFrame (T, n_predictor) – test inputs, no missing values assumed
        n_samples : int – number of bootstrap trajectories
 
        Returns
        -------
        np.ndarray of shape (T, n_target, n_samples)
            axis 0 → time step
            axis 1 → target column (same order as Y.columns at fit time)
            axis 2 → scenario index
        """
        if self._lasso is None:
            raise ValueError("Call fit_lasso(X, Y) first.")
        if self._lasso_errors is None:
            raise ValueError("No residuals found – re-run fit_lasso(X, Y).")
 
        T        = len(X)
        n_target = len(self._columns)
        n_train  = len(self._lasso_errors)
 
        point_forecasts = self.lasso_output(X).values  # (T, n_target)
 
        # Draw bootstrap indices: one row index per sample, shared across targets
        # so that cross-target residual correlation is preserved
        boot_idx = np.random.randint(0, n_train, size=(T, n_samples))  # (T, n_samples)
 
        # sampled_errors[t, s, :] = residual row drawn for time t, sample s
        sampled_errors = self._lasso_errors[boot_idx]   # (T, n_samples, n_target)
 
        # point_forecasts[:, np.newaxis, :] broadcasts to (T, n_samples, n_target)
        scenarios_tsn = point_forecasts[:, np.newaxis, :] + sampled_errors  # (T, n_samples, n_target)
 
        # Reorder to (T, n_target, n_samples) to match predict_LQC output convention
        return scenarios_tsn.transpose(0, 2, 1)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, filepath) -> None:
        """Serialize the full model to disk using joblib."""
        joblib.dump(self, filepath)
        print(f"Model saved to {filepath}")

    @staticmethod
    def load(filepath) -> "Lasso_forecaster":
        """Load a previously saved Lasso_forecaster from disk."""
        fp = Path(filepath)
        if not fp.exists():
            raise FileNotFoundError(f"No model found at {fp}")
        model = joblib.load(fp)
        print(f"Model loaded from {fp}")
        return model