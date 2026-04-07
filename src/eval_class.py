"""
ProbabilisticEvaluator
======================
Evaluates probabilistic forecasts from ensemble samples against ground truth.

Shapes
------
df_true    : (n_row, n_col)         – deterministic ground truth
df_sample  : (n_row, n_col, n_sample) – ensemble forecasts
origins    : (n_row, ...)            – reference values for directional accuracy
time       : DatetimeSeries of length n_row  – datetime index giving t_i for each row
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec


# EXEMPLE
# col = ['vwa_t1', 'vwa_t2', 'vwa_t3', 'vwa_t4', 'vwa_t5', 'vwa_t6','vwa_t7', 'vwa_t8']
# ev = ProbabilisticEvaluator(
#     origins=vwa_test["vwa_t0"],
#     df_true=vwa_test[col],
#     df_sample=forecast_naive,
#     time=vwa_test.index,
#     alpha=0.10,                # 90 % prediction interval for Winkler
#     energy_max_samples=200,    # cap ensemble for energy / variogram scores
# )
# ev.summary()
# ev.plot_dashboard()




# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _to_numpy(x) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return x.values
    return np.asarray(x)


def _hour_groups(time: pd.DatetimeIndex) -> dict[int, np.ndarray]:
    """Map hour-of-day → array of row indices."""
    hours = time.hour
    groups: dict[int, list[int]] = {}
    for idx, h in enumerate(hours):
        groups.setdefault(h, []).append(idx)
    return {h: np.array(idxs) for h, idxs in groups.items()}


# ──────────────────────────────────────────────────────────────────────────────
# main class
# ──────────────────────────────────────────────────────────────────────────────

class ProbabilisticEvaluator:
    """
    Evaluate probabilistic (ensemble) forecasts against ground truth.

    Parameters
    ----------
    origins : array-like, shape (n_row, *)
        Reference / origin values used for directional accuracy.
    df_true : array-like or pd.DataFrame, shape (n_row, n_col)
        Ground-truth observations.
    df_sample : array-like, shape (n_row, n_col, n_sample)
        Ensemble forecast samples.
    time : array-like of datetime
        Datetime stamps for each row (used to group by hour-of-day).
    alpha : float
        Nominal coverage for Winkler score (default 0.10 → 90 % interval).
    energy_max_samples : int
        Maximum number of ensemble members used when computing the Energy
        Score (subsampled randomly if n_sample exceeds this).  Default 200.
    seed : int
        Random seed for reproducible sub-sampling.
    """

    def __init__(
        self,
        origins,
        df_true,
        df_sample,
        time,
        *,
        alpha: float = 0.10,
        energy_max_samples: int = 200,
        seed: int = 42,
    ):
        self.origins = _to_numpy(origins)                         # (n_row, *)
        self.true = _to_numpy(df_true).astype(float)             # (n_row, n_col)
        self.samples = _to_numpy(df_sample).astype(float)        # (n_row, n_col, n_sample)
        self.time = pd.DatetimeIndex(time)
        self.alpha = alpha
        self.energy_max_samples = energy_max_samples
        self.rng = np.random.default_rng(seed)

        n_row, n_col = self.true.shape
        assert self.samples.shape[:2] == (n_row, n_col), (
            "df_sample must have shape (n_row, n_col, n_sample)"
        )
        assert len(self.time) == n_row, "time must have length n_row"

        self.n_row, self.n_col, self.n_sample = self.samples.shape
        self._hour_groups = _hour_groups(self.time)

        # ── sub-sample ensemble for energy / variogram scores ─────────────────
        if self.n_sample > self.energy_max_samples:
            idx = self.rng.choice(self.n_sample, size=self.energy_max_samples, replace=False)
            self._samples_es = self.samples[:, :, idx]          # (n_row, n_col, K)
        else:
            self._samples_es = self.samples
        self._K = self._samples_es.shape[2]

        # ── compute everything on init ────────────────────────────────────────
        self._compute_point_metrics()
        self._compute_energy_score()
        self._compute_variogram_score()
        self._compute_winkler_score()
        self._compute_directional_accuracy()

    # ══════════════════════════════════════════════════════════════════════════
    # PRIVATE – metric computation
    # ══════════════════════════════════════════════════════════════════════════

    # ── 1. point metrics (MAE, RMSE) ──────────────────────────────────────────
    def _compute_point_metrics(self):
        mean_pred = self.samples.mean(axis=2)                    # (n_row, n_col)
        err = mean_pred - self.true

        # per cell (i,j)
        self.mae_cell = np.abs(err)                              # (n_row, n_col)
        self.rmse_cell = err ** 2                                # (n_row, n_col), will sqrt after averaging

        # per column (n_col,) — average over rows
        self.mae_col  = self.mae_cell.mean(axis=0)               # (n_col,)
        self.rmse_col = np.sqrt(self.rmse_cell.mean(axis=0))     # (n_col,)

        # global
        self.mae_global  = float(self.mae_col.mean())
        self.rmse_global = float(self.rmse_col.mean())

        # per hour: for each hour, mean over the subset of rows → still (n_col,)
        self.mae_by_hour:  dict[int, np.ndarray] = {}
        self.rmse_by_hour: dict[int, np.ndarray] = {}
        for h, idxs in self._hour_groups.items():
            self.mae_by_hour[h]  = self.mae_cell[idxs].mean(axis=0)          # (n_col,)
            self.rmse_by_hour[h] = np.sqrt(self.rmse_cell[idxs].mean(axis=0))# (n_col,)

    # ── 2. energy score ───────────────────────────────────────────────────────
    def _energy_score_row(self, y: np.ndarray, S: np.ndarray) -> float:
        """
        ES(S, y) = E||S - y|| - ½ E||S - S'||
        y : (n_col,)
        S : (n_col, K)
        """
        K = S.shape[1]
        # E||S - y||
        diff_obs = np.linalg.norm(S.T - y, axis=1)              # (K,)
        term1 = diff_obs.mean()

        # E||S - S'||  – O(K²) but K ≤ energy_max_samples
        diffs = S[:, :, None] - S[:, None, :]                   # (n_col, K, K)
        norms = np.sqrt((diffs ** 2).sum(axis=0))               # (K, K)
        term2 = norms.sum() / (K * (K - 1)) if K > 1 else 0.0

        return float(term1 - 0.5 * term2)

    def _compute_energy_score(self):
        es = np.array([
            self._energy_score_row(self.true[i], self._samples_es[i])
            for i in range(self.n_row)
        ])                                                        # (n_row,)
        self.energy_score_row = es
        self.energy_score_global = float(es.mean())

        self.energy_score_by_hour: dict[int, float] = {}
        for h, idxs in self._hour_groups.items():
            self.energy_score_by_hour[h] = float(es[idxs].mean())

    # ── 3. variogram score ────────────────────────────────────────────────────
    def _compute_variogram_score(self, p: float = 0.5):
        """
        VS_p = Σ_{j≠k} w_jk ( |y_j-y_k|^p - E|S_j-S_k|^p )²
        Using uniform weights w_jk = 1.
        """
        n_col = self.n_col
        vs = np.zeros(self.n_row)
        for i in range(self.n_row):
            y = self.true[i]                                     # (n_col,)
            S = self._samples_es[i]                              # (n_col, K)
            # observed variogram
            obs_vario = np.abs(y[:, None] - y[None, :]) ** p    # (n_col, n_col)
            # expected variogram under forecast
            S_diff = np.abs(S[:, None, :] - S[None, :, :]) ** p # (n_col, n_col, K)
            exp_vario = S_diff.mean(axis=2)                      # (n_col, n_col)
            vs[i] = float(((obs_vario - exp_vario) ** 2).sum())

        self.variogram_score_row = vs                            # (n_row,)
        self.variogram_score_global = float(vs.mean())

        self.variogram_score_by_hour: dict[int, float] = {}
        for h, idxs in self._hour_groups.items():
            self.variogram_score_by_hour[h] = float(vs[idxs].mean())

    # ── 4. winkler score ──────────────────────────────────────────────────────
    def _compute_winkler_score(self):
        """
        Winkler score for a (1-α)*100 % prediction interval [l, u]:
          W = (u-l) + (2/α)*(l-y)*1(y<l) + (2/α)*(y-u)*1(y>u)
        """
        lo_q = self.alpha / 2
        hi_q = 1 - self.alpha / 2

        l = np.quantile(self.samples, lo_q, axis=2)             # (n_row, n_col)
        u = np.quantile(self.samples, hi_q, axis=2)             # (n_row, n_col)
        y = self.true

        width = u - l
        pen_lo = (2 / self.alpha) * np.maximum(l - y, 0)
        pen_hi = (2 / self.alpha) * np.maximum(y - u, 0)

        winkler_cell = width + pen_lo + pen_hi                   # (n_row, n_col)
        self.winkler_cell = winkler_cell

        # per column (n_col,) — average over rows
        self.winkler_col = winkler_cell.mean(axis=0)             # (n_col,)

        # global
        self.winkler_global = float(self.winkler_col.mean())

        # per hour → (n_col,) for each hour
        self.winkler_by_hour: dict[int, np.ndarray] = {}
        for h, idxs in self._hour_groups.items():
            self.winkler_by_hour[h] = winkler_cell[idxs].mean(axis=0)        # (n_col,)

    # ── 5. directional accuracy ───────────────────────────────────────────────
    def _compute_directional_accuracy(self):
        """
        For each cell (i,j) and each sample k:
            da_sample[i,j,k] = 1 if sign(sample[i,j,k] - origin[i]) == sign(true[i,j] - origin[i])
        Cell-level DA = mean over k (fraction of samples with correct direction).
        Column-level DA = mean over i (rows).
        """
        orig = self.origins
        if orig.ndim == 1:
            orig = orig[:, None]                                  # (n_row, 1)

        true_dir   = np.sign(self.true - orig)                   # (n_row, n_col)
        # broadcast: true_dir[:,:,None] vs sample directions (n_row, n_col, n_sample)
        sample_dir = np.sign(self.samples - orig[:, :, None])    # (n_row, n_col, n_sample)

        # per-sample binary correctness, averaged over samples → cell-level DA
        correct_sample = (sample_dir == true_dir[:, :, None]).astype(float)
        self.dir_acc_cell = correct_sample.mean(axis=2)          # (n_row, n_col)

        # per column (n_col,) — average over rows
        self.dir_acc_col = self.dir_acc_cell.mean(axis=0)        # (n_col,)

        # global
        self.dir_acc_global = float(self.dir_acc_col.mean())

        # per hour → (n_col,) for each hour
        self.dir_acc_by_hour: dict[int, np.ndarray] = {}
        for h, idxs in self._hour_groups.items():
            self.dir_acc_by_hour[h] = self.dir_acc_cell[idxs].mean(axis=0)   # (n_col,)

    # ══════════════════════════════════════════════════════════════════════════
    # PUBLIC – summary
    # ══════════════════════════════════════════════════════════════════════════

    def summary(self) -> pd.DataFrame:
        """
        Return a tidy DataFrame of global & per-hour metrics.
        Per-hour values are (n_col,) arrays; they are reported here as their
        mean across columns (scalar) for a compact overview.
        """
        rows = []
        hours = sorted(self._hour_groups.keys())

        def _add(scope, mae=None, rmse=None, es=None, vs=None, wk=None, da=None):
            rows.append(dict(scope=scope, MAE=mae, RMSE=rmse,
                             EnergyScore=es, VariogramScore=vs,
                             WinklerScore=wk, DirAcc=da))

        _add("global",
             mae=self.mae_global,
             rmse=self.rmse_global,
             es=self.energy_score_global,
             vs=self.variogram_score_global,
             wk=self.winkler_global,
             da=self.dir_acc_global)

        for h in hours:
            _add(f"hour={h:02d}",
                 mae=float(self.mae_by_hour[h].mean()),
                 rmse=float(self.rmse_by_hour[h].mean()),
                 es=self.energy_score_by_hour[h],
                 vs=self.variogram_score_by_hour[h],
                 wk=float(self.winkler_by_hour[h].mean()),
                 da=float(self.dir_acc_by_hour[h].mean()))

        return pd.DataFrame(rows).set_index("scope")

    # ══════════════════════════════════════════════════════════════════════════
    # PUBLIC – visualizations
    # ══════════════════════════════════════════════════════════════════════════

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _candle_stats(matrix: np.ndarray, axis: int) -> tuple:
        """
        For a 2-D matrix compute box-plot stats along `axis`.
        Returns (median, q25, q75, min, max) each of shape = remaining dim.
        """
        med = np.median(matrix, axis=axis)
        q25 = np.percentile(matrix, 25, axis=axis)
        q75 = np.percentile(matrix, 75, axis=axis)
        mn  = matrix.min(axis=axis)
        mx  = matrix.max(axis=axis)
        return med, q25, q75, mn, mx

    @staticmethod
    def _draw_candles(ax, x, med, q25, q75, mn, mx, color, width=0.6, label=None):
        """Draw candlestick chart on `ax`."""
        for i, xi in enumerate(x):
            # whisker
            # ax.plot([xi, xi], [mn[i], mx[i]], color=color, lw=1, zorder=1)
            # IQR box
            ax.bar(xi, q75[i] - q25[i], bottom=q25[i],
                   width=width, color=color, alpha=0.5, zorder=2)
            # median line
            ax.plot([xi - width/2, xi + width/2], [med[i], med[i]],
                    color=color, lw=2, zorder=3)
        if label:
            ax.bar(0, 0, color=color, alpha=0.5, label=label)   # legend proxy

    # ── 1. per-cell candle across rows (one panel per col) ───────────────────

    def plot_cell_candle_across_rows(
        self,
        metric: str = "mae",
        figsize=None,
        cols_to_show: Optional[list[int]] = None,
    ) -> plt.Figure:
        """
        For each column j, draw a candlestick distribution of the metric
        value across all rows (i).

        metric : 'mae' | 'rmse_sq' | 'winkler' | 'dir_acc'
        """
        cell_map = dict(
            mae=self.mae_cell,
            rmse_sq=self.rmse_cell,
            winkler=self.winkler_cell,
            dir_acc=self.dir_acc_cell,
        )
        if metric not in cell_map:
            raise ValueError(f"metric must be one of {list(cell_map)}")

        data = cell_map[metric]                                   # (n_row, n_col)
        cols = cols_to_show or list(range(self.n_col))
        data = data[:, cols]

        fig, ax = plt.subplots(figsize=figsize or (max(8, len(cols) * 0.6), 5))
        x = np.arange(len(cols))
        med, q25, q75, mn, mx = self._candle_stats(data, axis=0)
        self._draw_candles(ax, x, med, q25, q75, mn, mx,
                           color="#2563EB", label="IQR / median / range")

        ax.set_xticks(x)
        ax.set_xticklabels([f"col {c}" for c in cols], rotation=45, ha="right")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{metric.upper()} distribution across rows — per column")
        ax.legend()
        fig.tight_layout()
        return fig

    # ── 2. per-cell candle by hour (one plot per metric) ─────────────────────

    def plot_cell_candle_by_hour(
        self,
        metric: str = "mae",
        figsize=None,
    ) -> plt.Figure:
        """
        Candlestick per hour-of-day.
        Each candle shows the distribution across **columns** of the per-column
        metric average for that hour  (i.e. the (n_col,) vector stored in the
        by_hour dict).

        metric : 'mae' | 'rmse' | 'winkler' | 'dir_acc'
        """
        by_hour_map = dict(
            mae=self.mae_by_hour,
            rmse=self.rmse_by_hour,
            winkler=self.winkler_by_hour,
            dir_acc=self.dir_acc_by_hour,
        )
        if metric not in by_hour_map:
            raise ValueError(f"metric must be one of {list(by_hour_map)}")

        by_hour = by_hour_map[metric]                            # dict[int, (n_col,)]
        hours = sorted(by_hour.keys())

        fig, ax = plt.subplots(figsize=figsize or (max(8, len(hours) * 0.7), 5))
        x = np.arange(len(hours))

        # each hour → (n_col,) vector; candle summarises spread across columns
        hour_vecs = [by_hour[h] for h in hours]
        med = np.array([np.median(v) for v in hour_vecs])
        q25 = np.array([np.percentile(v, 25) for v in hour_vecs])
        q75 = np.array([np.percentile(v, 75) for v in hour_vecs])
        mn  = np.array([v.min() for v in hour_vecs])
        mx  = np.array([v.max() for v in hour_vecs])

        self._draw_candles(ax, x, med, q25, q75, mn, mx,
                           color="#16A34A", label="spread across columns")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{h:02d}h" for h in hours], rotation=45, ha="right")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{metric.upper()} by hour-of-day (candle = spread across columns)")
        ax.legend()
        fig.tight_layout()
        return fig

    # ── 3. energy / variogram score time-series + by-hour candle ─────────────

    def plot_multivariate_scores(self, figsize=None) -> plt.Figure:
        """
        Two-panel figure:
          top    – energy & variogram score per row (time series)
          bottom – per-hour candle of energy score
        """
        fig, axes = plt.subplots(2, 1, figsize=figsize or (12, 8))

        # ── top panel: time series ────────────────────────────────────────────
        ax = axes[0]
        t = np.arange(self.n_row)
        ax.plot(t, self.energy_score_row, lw=1, color="#7C3AED",
                label="Energy Score", alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(t, self.variogram_score_row, lw=1, color="#DC2626",
                 label="Variogram Score", alpha=0.6)
        ax.set_xlabel("Row index")
        ax.set_ylabel("Energy Score", color="#7C3AED")
        ax2.set_ylabel("Variogram Score", color="#DC2626")
        ax.set_title("Multivariate Scores — per observation")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        # ── bottom panel: per-hour candle of energy score ─────────────────────
        ax = axes[1]
        hours = sorted(self._hour_groups.keys())
        hour_es = [self.energy_score_row[self._hour_groups[h]] for h in hours]
        x = np.arange(len(hours))
        med = np.array([np.median(v) for v in hour_es])
        q25 = np.array([np.percentile(v, 25) for v in hour_es])
        q75 = np.array([np.percentile(v, 75) for v in hour_es])
        mn  = np.array([v.min() for v in hour_es])
        mx  = np.array([v.max() for v in hour_es])
        self._draw_candles(ax, x, med, q25, q75, mn, mx,
                           color="#7C3AED", label="Energy Score IQR")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h:02d}h" for h in hours], rotation=45, ha="right")
        ax.set_ylabel("Energy Score")
        ax.set_title("Energy Score by hour-of-day")
        ax.legend()

        fig.tight_layout()
        return fig

    # ── 4. full dashboard ─────────────────────────────────────────────────────

    def plot_dashboard(self, figsize=None) -> plt.Figure:
        """
        6-panel summary dashboard covering all metrics.
        """
        hours = sorted(self._hour_groups.keys())
        x_h = np.arange(len(hours))
        lbl_h = [f"{h:02d}h" for h in hours]

        fig = plt.figure(figsize=figsize or (18, 14))
        gs = GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.4)

        palette = {
            "mae":    "#2563EB",
            "rmse":   "#0891B2",
            "es":     "#7C3AED",
            "vs":     "#DC2626",
            "wk":     "#D97706",
            "da":     "#16A34A",
        }

        def _bar(ax, vals_dict, title, ylabel, color):
            """vals_dict maps hour → scalar or (n_col,) array; plots mean per hour."""
            hours_ = sorted(vals_dict)
            vals = [float(np.mean(vals_dict[h])) for h in hours_]
            ax.bar(np.arange(len(hours_)), vals, color=color, alpha=0.75)
            ax.set_xticks(np.arange(len(hours_)))
            ax.set_xticklabels([f"{h:02d}h" for h in hours_], rotation=45, ha="right", fontsize=7)
            ax.set_title(title, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8)

        # MAE by hour
        ax = fig.add_subplot(gs[0, 0])
        _bar(ax, self.mae_by_hour, "MAE by hour (mean over cols)", "MAE", palette["mae"])

        # RMSE by hour
        ax = fig.add_subplot(gs[0, 1])
        _bar(ax, self.rmse_by_hour, "RMSE by hour (mean over cols)", "RMSE", palette["rmse"])

        # Winkler by hour
        ax = fig.add_subplot(gs[0, 2])
        _bar(ax, self.winkler_by_hour, f"Winkler ({int((1-self.alpha)*100)}% PI) by hour",
             "Winkler", palette["wk"])

        # Energy score by hour – candle (energy_score_row stays (n_row,), group by hour)
        ax = fig.add_subplot(gs[1, 0])
        hour_es = [self.energy_score_row[self._hour_groups[h]] for h in hours]
        med = np.array([np.median(v) for v in hour_es])
        q25 = np.array([np.percentile(v, 25) for v in hour_es])
        q75 = np.array([np.percentile(v, 75) for v in hour_es])
        mn  = np.array([v.min() for v in hour_es])
        mx  = np.array([v.max() for v in hour_es])
        self._draw_candles(ax, x_h, med, q25, q75, mn, mx,
                           color=palette["es"], width=0.5)
        ax.set_xticks(x_h); ax.set_xticklabels(lbl_h, rotation=45, ha="right", fontsize=7)
        ax.set_title("Energy Score by hour", fontsize=9)
        ax.set_ylabel("Energy Score", fontsize=8)

        # Variogram by hour
        ax = fig.add_subplot(gs[1, 1])
        _bar(ax, self.variogram_score_by_hour, "Variogram Score by hour",
             "Var. Score", palette["vs"])

        # Dir. Accuracy by hour (mean over cols per hour)
        ax = fig.add_subplot(gs[1, 2])
        _bar(ax, self.dir_acc_by_hour, "Directional Accuracy by hour",
             "Accuracy", palette["da"])
        ax.set_ylim(0, 1)
        ax.axhline(0.5, ls="--", color="grey", lw=0.8)

        # MAE per column — candle over rows
        ax = fig.add_subplot(gs[2, 0])
        x_c = np.arange(self.n_col)
        med, q25, q75, mn, mx = self._candle_stats(self.mae_cell, axis=0)
        self._draw_candles(ax, x_c, med, q25, q75, mn, mx,
                           color=palette["mae"], width=0.6)
        ax.set_title("MAE per column (candle over rows)", fontsize=9)
        ax.set_xlabel("Column j", fontsize=8); ax.set_ylabel("MAE", fontsize=8)

        # Winkler per column — candle over rows
        ax = fig.add_subplot(gs[2, 1])
        med, q25, q75, mn, mx = self._candle_stats(self.winkler_cell, axis=0)
        self._draw_candles(ax, x_c, med, q25, q75, mn, mx,
                           color=palette["wk"], width=0.6)
        ax.set_title("Winkler per column (candle over rows)", fontsize=9)
        ax.set_xlabel("Column j", fontsize=8); ax.set_ylabel("Winkler", fontsize=8)

        # Dir. Acc per column — candle over rows
        ax = fig.add_subplot(gs[2, 2])
        med, q25, q75, mn, mx = self._candle_stats(self.dir_acc_cell, axis=0)
        self._draw_candles(ax, x_c, med, q25, q75, mn, mx,
                           color=palette["da"], width=0.6)
        ax.set_title("Dir. Acc per column (candle over rows)", fontsize=9)
        ax.set_xlabel("Column j", fontsize=8); ax.set_ylabel("Accuracy", fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.axhline(0.5, ls="--", color="grey", lw=0.8)

        fig.suptitle("Probabilistic Forecast Evaluation — Dashboard", fontsize=13, y=1.01)
        return fig

    # ── 5. coverage plot ──────────────────────────────────────────────────────

    def plot_coverage(self, col: int = 0, figsize=None) -> plt.Figure:
        """
        Fan / coverage chart for a single column `col`.
        Shows truth vs. ensemble quantile bands over rows.
        """
        quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]
        S = self.samples[:, col, :]                              # (n_row, n_sample)
        q = np.quantile(S, quantiles, axis=1)                   # (5, n_row)
        t = np.arange(self.n_row)

        fig, ax = plt.subplots(figsize=figsize or (12, 4))
        ax.fill_between(t, q[0], q[4], alpha=0.15, color="#7C3AED", label="5–95%")
        ax.fill_between(t, q[1], q[3], alpha=0.30, color="#7C3AED", label="25–75%")
        ax.plot(t, q[2], lw=1.2, color="#7C3AED", label="Median")
        ax.plot(t, self.true[:, col], lw=1, color="#DC2626", label="Truth", zorder=5)
        ax.set_xlabel("Row index")
        ax.set_ylabel("Value")
        ax.set_title(f"Coverage chart — column {col}")
        ax.legend()
        fig.tight_layout()
        return fig