## EXEMPLE à modifier plus tard


import pandas as pd
from src import get_client, plot_probabilistic_forecast, flatten_time_index
from src.metrics import evaluate_all
from src.models import GaussianCopulaForecaster # Ton modèle

def run_benchmark():
    # 1. RÉCUPÉRATION DES DONNÉES
    client = get_client()
    # Ici tu appelles ton script de preprocessing pour avoir X_train, y_train, etc.
    # X_train, y_train, X_test, y_test = get_prepared_data()

    # 2. INITIALISATION DES MODÈLES À COMPARER
    models = {
        "GaussianCopula": GaussianCopulaForecaster(n_samples=100),
        # "DeepAR": DeepARForecaster(), <-- Quand ton collègue l'aura fini
    }

    results = []

    # 3. BOUCLE DE BENCHMARK
    for name, model in models.items():
        print(f"🚀 Running {name}...")
        
        # Entraînement et Prédiction
        model.fit(X_train, y_train)
        scenarios = model.predict(X_test)

        # Calcul des scores
        y_true_flat = y_test.values.flatten()
        scores = evaluate_all(y_true_flat, scenarios)
        scores['model'] = name
        results.append(scores)

        # Génération et sauvegarde du graphique
        time_axis = flatten_time_index(y_test.index)
        fig = plot_probabilistic_forecast(y_true_flat, scenarios, time_axis, title=f"Result: {name}")
        fig.savefig(f"figures/forecast_{name}.png")

    # 4. SAUVEGARDE DU TABLEAU FINAL
    df_results = pd.DataFrame(results)
    df_results.to_csv("results/benchmark_scores.csv", index=False)
    print("✅ Benchmark terminé. Scores sauvegardés dans results/benchmark_scores.csv")

if __name__ == "__main__":
    run_benchmark()

