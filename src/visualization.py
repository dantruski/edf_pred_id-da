import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

def plot_probabilistic_forecast(y_true, scenarios, time_axis, title="Benchmark Forecast"):
    """
    Génère un Fan Chart standardisé pour le projet.
    
    y_true : array-like (N,) - La réalité aplatie
    scenarios : array-like (S, N) - S scénarios pour les N points temporels
    time_axis : DatetimeIndex (N,)
    """
    # Calcul des statistiques
    median = np.median(scenarios, axis=0)
    p5, p25, p75, p95 = np.percentile(scenarios, [5, 25, 75, 95], axis=0)

    plt.figure(figsize=(15, 7))
    plt.fill_between(time_axis, p5, p95, color='royalblue', alpha=0.2, label='90% PI')
    plt.fill_between(time_axis, p25, p75, color='royalblue', alpha=0.4, label='50% PU')
    plt.plot(time_axis, median, color='darkblue', linewidth=1.5, label='Predicted Median', linestyle='--')
    plt.plot(time_axis, y_true, color='black', linewidth=2, label='Réalisation (Actual)')

    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel("Value")
    plt.xlabel("Date")
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3, linestyle=':')

    plt.gcf().autofmt_xdate()
    
    plt.tight_layout()
    return plt.gcf()


def flatten_time_index(index):
    """
    Expands hourly index of length T into 15-min index of length 4*T
    """
    new_index = []

    for t in index:
        new_index.extend([
            t,
            t + pd.Timedelta(minutes=15),
            t + pd.Timedelta(minutes=30),
            t + pd.Timedelta(minutes=45),
        ])

    return pd.DatetimeIndex(new_index)


def draw_results(df_results):
    metrics = [c for c in df_results.columns if c != "model"]
    n = len(metrics)

    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(1, n, figsize=(6*n, 6))
    if n == 1:
        axes = [axes]

    ranks = df_results[metrics].rank(axis=0, ascending=True).mean(axis=1)
    order = df_results.loc[ranks.sort_values().index, "model"].tolist()

    for ax, m in zip(axes, metrics):
        sns.barplot(data=df_results, x="model", y=m, order=order, ax=ax, errorbar=None)
        ax.set_title(m)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        for p in ax.patches:
            ax.text(
                p.get_x() + p.get_width()/2,
                p.get_height(),
                f"{p.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=11
            )

    fig.suptitle("Average benchmark scores")
    fig.tight_layout()
    return fig