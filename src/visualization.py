import matplotlib.pyplot as plt
import numpy as np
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