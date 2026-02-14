import numpy as np

def mae(y_true, y_pred_mean):
    """Mean Absolute Error"""
    return np.mean(np.abs(y_true - y_pred_mean))

def mse(y_true, y_pred_mean):
    """Mean Squared Error"""
    return np.mean((y_true - y_pred_mean)**2)

def rmse(y_true, y_pred_mean):
    """Root Mean Squared Error"""
    return np.sqrt(mse(y_true, y_pred_mean))

def crps(y_true, y_scenarios):
    """
    Continuous Ranked Probability Score for a set of scenarios.
    y_true: (N,)
    y_scenarios: (N, S) - S is the number of simulations
    """
    n = y_scenarios.shape[1]
    term_1 = np.mean(np.abs(y_scenarios - y_true[:, None]), axis=1) #mean difference between scenarios and true prediction
    y_scenarios_sorted = np.sort(y_scenarios, axis=1)
    term_2 = np.mean([np.abs(y_scenarios_sorted[:, i] - y_scenarios_sorted[:, j]) #measure of over- or under-dispersion
                     for i in range(n) for j in range(n)]) / (2 * n**2)
    
    return np.mean(term_1 - term_2)

def energy_score(y_true, y_scenarios):
    """
    Multivariate extension of CRPS.
    y_true: (N, D) - D dimensions
    y_scenarios: (S, N, D)
    """
    s = y_scenarios.shape[0]
    term_1 = np.mean([np.linalg.norm(y_scenarios[i] - y_true) for i in range(s)])
    term_2 = 0
    for i in range(s):
        for j in range(s):
            term_2 += np.linalg.norm(y_scenarios[i] - y_scenarios[j])
    term_2 /= (2 * s**2)
    
    return term_1 - term_2

def variogram_score(y_true, y_scenarios, p=0.5):
    """
    Variogram score of parameter p. Evaluates the model's ability to capture temporal correlation.
    """
    n_dims = y_true.shape[0]
    score = 0
    for i in range(n_dims):
        for j in range(n_dims):
            diff_true = np.abs(y_true[i] - y_true[j])**p
            diff_ensemble = np.mean(np.abs(y_scenarios[:, i] - y_scenarios[:, j])**p, axis=0)
            score += (diff_true - diff_ensemble)**2
    return score

def evaluate_all(y_true, y_scenarios):
    '''
    Returns all metrics
    '''
    y_mean = np.mean(y_scenarios, axis=1)
    return {
        "RMSE": rmse(y_true, y_mean),
        "CRPS": crps(y_true, y_scenarios),
        "EnergyScore": energy_score(y_true, y_scenarios.T) }