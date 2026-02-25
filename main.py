import pandas as pd
from src.visualization import plot_probabilistic_forecast, flatten_time_index, draw_results
from src.preprocessing import preprocess_df
from src.metrics import evaluate_all

from src.models.GaussianCopula import GaussianCopula
# from src.models.XGBoostCDP import XGBoostCDP
from src.models.RealNVP import RealNVP
from src.models.Historical import Historical_Benchmark
from src.models.SplineFlow import SplineFlow

def run_benchmark():
    df_final = pd.read_csv('./data/processed/final_features.csv')
    conditioning_cols = [ # this is where we can easily change what is being conditioned on (e.g. lag depth)
    'da', 'load_error', 'solar_error', 'wind_error',
    'spread_Q1_lag1h', 'spread_Q2_lag1h', 'spread_Q3_lag1h', 'spread_Q4_lag1h',
    'sin(t)', 'cos(t)'
]
    
    X_train, X_test, y_train, y_test = preprocess_df(df_final, x_cols=conditioning_cols,n_test=300  ) #TODO: This is where we should be able to choose
        # another preprocessing function, which makes spread the y target
    print(f"Columns used for conditioning : {X_train.columns}")

    models = {
        "GaussianCopula": GaussianCopula(n_samples=500),
        "RealNVP": RealNVP(n_samples=500, n_blocks=2, hidden=64),
        "RealNVP_v2": RealNVP(n_samples=500, n_blocks=2, hidden=32),
        "RealNVP_v3": RealNVP(n_samples=500, n_blocks=4, hidden=32),
        "Historical": Historical_Benchmark(n_samples=500)
    }

    results = []

    # 3. BOUCLE DE BENCHMARK
    for name, model in models.items():
        print(f"Running {name}...")
        
        # Entraﾃｮnement et Prﾃｩdiction
        model.fit(X_train, y_train)
        scenarios = model.predict(X_test)

        # Calcul des scores
        y_true_flat = y_test.values.flatten()
        scores = evaluate_all(y_true_flat, scenarios.T)
        scores['model'] = name
        results.append(scores)
 
        # Gﾃｩnﾃｩration et sauvegarde du graphique
        time_axis = flatten_time_index(y_test.index)
        fig = plot_probabilistic_forecast(y_true_flat, scenarios, time_axis, title=f"Result: {name}")
        fig.savefig(f"figures/forecast_{name}.png")

    # 4. SAUVEGARDE DU TABLEAU FINAL ET VISUALISATION DES RESULTATS
    df_results = pd.DataFrame(results)
    df_results.to_csv("results/benchmark_scores.csv", index=False)
    fig = draw_results(df_results)
    fig.savefig(f"figures/benchmark_scores.png")
    print("Benchmark terminﾃｩ. Scores sauvegardes dans results/benchmark_scores.csv")

if __name__ == "__main__":
    run_benchmark()



