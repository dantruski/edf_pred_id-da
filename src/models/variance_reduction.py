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
        # Always use the column names learned at fit() time, not whatever
        # col_names was extracted from the input (which may be None or differ).
        if self._col_names is not None:
            return pd.DataFrame(arr, columns=self._col_names)
        return arr

    # ------------------------------------------------------------------
    # ECDF-based interpolators
    # ------------------------------------------------------------------

    def _build_pit_interpolators(self, arr: np.ndarray) -> None:
        """Build one forward + one inverse interpolator per column.

        FIX: duplicate x-values in sorted_col make interp1d non-monotonic,
        causing NaNs for inputs that land on those x-values.  We aggregate
        duplicates by averaging their quantile levels before building the
        interpolator, guaranteeing strict monotonicity on both axes.
        """
        n_rows, n_cols = arr.shape
        self._fwd = []
        self._inv = []

        for j in range(n_cols):
            col = arr[:, j]
            sorted_col = np.sort(col)

            # ECDF quantile levels: mid-point rule → strictly inside (0, 1)
            q = (np.arange(n_rows) + 0.5) / n_rows
            q_clamped = np.clip(q, self.eps, 1.0 - self.eps)

            # ----------------------------------------------------------
            # Deduplicate x-values (FIX for repeated-value NaNs)
            # When multiple rows share the same value, average their
            # quantile levels so the x-axis is strictly increasing.
            # ----------------------------------------------------------
            unique_x, inverse_idx = np.unique(sorted_col, return_inverse=True)
            if len(unique_x) < len(sorted_col):
                # Average q for each group of identical x values
                unique_q = np.zeros(len(unique_x))
                counts = np.bincount(inverse_idx)
                np.add.at(unique_q, inverse_idx, q_clamped)
                unique_q /= counts
                # Re-clamp after averaging (should already be in range)
                unique_q = np.clip(unique_q, self.eps, 1.0 - self.eps)
            else:
                unique_x = sorted_col
                unique_q = q_clamped
            
            keep =~np.isnan(unique_x) & ~np.isnan(unique_q)
            unique_x = unique_x[keep]
            unique_q = unique_q[keep]




            # Forward: x → u
            fwd = interp1d(
                unique_x,
                unique_q,
                kind="linear",
                bounds_error=False,
                fill_value=(self.eps, 1.0 - self.eps),  # safe tail values
            )
            # Inverse: u → x
            inv = interp1d(
                unique_q,
                unique_x,
                kind="linear",
                bounds_error=False,
                fill_value=(unique_x[0], unique_x[-1]),  # clamp to training range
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
            self._means = np.nanmean(arr, axis=0)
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
            Values outside the training range are clipped to the nearest
            boundary rather than producing NaNs.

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
                u = fwd(arr[:, j])
                # Safety net: interp1d fill_value handles OOB, but guard NaNs
                # from any other source (e.g. NaN inputs)
                out[:, j] = np.clip(u, self.eps, 1.0 - self.eps)

        else:  # "gaussian"
            out = np.empty_like(arr)
            for j, fwd in enumerate(self._fwd):
                u = fwd(arr[:, j])
                u = np.clip(u, self.eps, 1.0 - self.eps)
                out[:, j] = stats.norm.ppf(u)

        # Final NaN safety net: replace any residual NaN with 0 (neutral value)
        # and ±inf with the largest finite float of the appropriate sign.
        # out = np.nan_to_num(out, nan=0.0, posinf=np.finfo(float).max, neginf=np.finfo(float).min)
        res = self._wrap_output(out, self._col_names)
        if isinstance(X, (pd.DataFrame, pd.Series)):
            res.index = X.index
        return res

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
                # Clip inputs to [eps, 1-eps] so the inverse interpolator
                # never receives values outside its domain
                u = np.clip(arr[:, j], self.eps, 1.0 - self.eps)
                out[:, j] = inv(u)

        else:  # "gaussian"
            out = np.empty_like(arr)
            for j, inv in enumerate(self._inv):
                u = stats.norm.cdf(arr[:, j])           # N(0,1) → U[0,1]
                u = np.clip(u, self.eps, 1.0 - self.eps)
                out[:, j] = inv(u)                       # U[0,1] → original

        # Final NaN safety net
        # out = np.nan_to_num(out, nan=0.0, posinf=np.finfo(float).max, neginf=np.finfo(float).min)

        res = self._wrap_output(out, self._col_names)
        if isinstance(X, (pd.DataFrame, pd.Series)):
            res.index = X.index
        return res