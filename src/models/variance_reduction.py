from __future__ import annotations
 
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import interp1d
from typing import Literal, Union


ArrayLike = Union[np.ndarray, pd.DataFrame]
 
Method = Literal["standardize", "uniform", "gaussian"]
 
 
class VarianceReduction:
    """
    Variance-reduction transformer that can be fit on training data and then
    applied (or inverted) on any data sharing the same number of columns.
 
    Parameters
    ----------
    method : {"standardize", "uniform", "gaussian"}
        • "standardize" – z-score per column: (x - μ) / σ
        • "uniform"     – Probability Integral Transform to U[0,1]
        • "gaussian"    – PIT chained through Φ⁻¹ to N(0,1)
    eps : float
        Small offset added to ECDF quantile boundaries so that the forward
        transform never outputs exactly 0 or 1 (avoids ±∞ in the Gaussian
        variant).  Default: 1e-6.
    """
 
    def __init__(self, method: Method = "standardize", eps: float = 1e-6) -> None:
        if method not in ("standardize", "uniform", "gaussian"):
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose one of: 'standardize', 'uniform', 'gaussian'."
            )
        self.method = method
        self.eps = eps
 
        # filled by fit()
        self._n_cols: int | None = None
        self._col_names: list[str] | None = None  # kept if input was a DataFrame
 
        # standardize: per-column mean / std
        self._means: np.ndarray | None = None
        self._stds: np.ndarray | None = None
 
        # PIT: per-column forward (x → u) and inverse (u → x) interpolators
        self._fwd: list[interp1d] | None = None
        self._inv: list[interp1d] | None = None
 
    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
 
    @staticmethod
    def _to_array(X: ArrayLike) -> tuple[np.ndarray, list[str] | None]:
        """Return (ndarray float64, column_names | None)."""
        if isinstance(X, pd.DataFrame):
            return X.to_numpy(dtype=np.float64), list(X.columns)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr, None
 
    def _check_fitted(self) -> None:
        if self._n_cols is None:
            raise RuntimeError("Call fit() before apply() or apply_inverse().")
 
    def _check_cols(self, arr: np.ndarray) -> None:
        if arr.shape[1] != self._n_cols:
            raise ValueError(
                f"Expected {self._n_cols} columns, got {arr.shape[1]}."
            )
 
    def _wrap_output(
        self, arr: np.ndarray, col_names: list[str] | None
    ) -> np.ndarray | pd.DataFrame:
        """Return DataFrame if the *fitted* data was a DataFrame, else ndarray."""
        if self._col_names is not None:
            return pd.DataFrame(arr, columns=self._col_names)
        return arr
 
    # ------------------------------------------------------------------
    # ECDF-based interpolators
    # ------------------------------------------------------------------
 
    def _build_pit_interpolators(self, arr: np.ndarray) -> None:
        """Build one forward + one inverse interpolator per column."""
        n_rows, n_cols = arr.shape
        self._fwd = []
        self._inv = []
 
        for j in range(n_cols):
            col = arr[:, j]
            sorted_col = np.sort(col)
 
            # ECDF quantile levels: use mid-point rule so no exact 0/1
            # q_i = (i + 0.5) / n  →  lies strictly inside (0, 1)
            q = (np.arange(n_rows) + 0.5) / n_rows
 
            # Clamp to [eps, 1-eps] for safety
            q_clamped = np.clip(q, self.eps, 1.0 - self.eps)
 
            # Forward: x → u  (needs extrapolation at tails)
            fwd = interp1d(
                sorted_col,
                q_clamped,
                kind="linear",
                bounds_error=False,
                fill_value=(self.eps, 1.0 - self.eps),
            )
            # Inverse: u → x
            inv = interp1d(
                q_clamped,
                sorted_col,
                kind="linear",
                bounds_error=False,
                fill_value=(sorted_col[0], sorted_col[-1]),
            )
 
            self._fwd.append(fwd)
            self._inv.append(inv)
 
    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
 
    def fit(self, X: ArrayLike) -> "VarianceReduction":
        """
        Learn parameters from training data.
 
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
 
        Returns
        -------
        self
        """
        arr, col_names = self._to_array(X)
        if arr.ndim != 2:
            raise ValueError("X must be 2-D.")
 
        self._n_cols = arr.shape[1]
        self._col_names = col_names
 
        if self.method == "standardize":
            self._means = np.nanmean(arr, axis=0)  # ignores NaNs
            self._stds = np.nanstd(arr, axis=0, ddof=0)
            # Avoid division by zero for constant columns
            self._stds[self._stds == 0.0] = 1.0
 
        else:  # "uniform" or "gaussian"
            self._build_pit_interpolators(arr)
 
        return self
 
    def apply(self, X: ArrayLike) -> np.ndarray | pd.DataFrame:
        """
        Transform X using the parameters learned during fit().
 
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
 
        Returns
        -------
        Transformed array or DataFrame (same type as the data passed to fit()).
        """
        self._check_fitted()
        arr, _ = self._to_array(X)
        self._check_cols(arr)
 
        if self.method == "standardize":
            out = (arr - self._means) / self._stds
 
        elif self.method == "uniform":
            out = np.empty_like(arr)
            for j, fwd in enumerate(self._fwd):
                out[:, j] = fwd(arr[:, j])
 
        else:  # "gaussian"
            out = np.empty_like(arr)
            for j, fwd in enumerate(self._fwd):
                u = fwd(arr[:, j])
                out[:, j] = stats.norm.ppf(u)
 
        return self._wrap_output(out, _ )
 
    def apply_inverse(self, X: ArrayLike) -> np.ndarray | pd.DataFrame:
        """
        Invert the transformation.
 
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data in the *transformed* space.
 
        Returns
        -------
        Data back in the original space (same type as data passed to fit()).
        """
        self._check_fitted()
        arr, _ = self._to_array(X)
        self._check_cols(arr)
 
        if self.method == "standardize":
            out = arr * self._stds + self._means
 
        elif self.method == "uniform":
            out = np.empty_like(arr)
            for j, inv in enumerate(self._inv):
                out[:, j] = inv(arr[:, j])
 
        else:  # "gaussian"
            out = np.empty_like(arr)
            for j, inv in enumerate(self._inv):
                u = stats.norm.cdf(arr[:, j])        # N(0,1) → U[0,1]
                out[:, j] = inv(u)                   # U[0,1] → original
 
        return self._wrap_output(out, _)