import numpy as np
import statsmodels.api as sm
from scipy.stats import norm, multivariate_normal


class GaussianCopula:
    def __init__(self, n_samples=1000, n_q=20):
        self.q_levels = np.linspace(0.01, 0.99, n_q)
        self.marginals = None
        self.corr = None
        self.dim = None
        self.n_samples = n_samples

    def fit(self, X_train, y_train):
        self.dim = y_train.shape[1]
        Xc = sm.add_constant(X_train, has_constant="add")

        # Quantile regression per dimension
        self.marginals = []
        for i in range(self.dim):
            target = y_train.iloc[:, i]
            models = [sm.QuantReg(target, Xc).fit(q=q) for q in self.q_levels]
            self.marginals.append(models)

        # Gaussian copula correlation (Spearman rank)
        self.corr = y_train.corr(method="spearman").values
        self.corr = (self.corr + self.corr.T) / 2.0
        np.fill_diagonal(self.corr, 1.0)
        self.corr += 1e-8 * np.eye(self.dim)

        return self

    def predict(self, X_test):
        n_samples = self.n_samples
        Xc = sm.add_constant(X_test, has_constant="add")
        all_scenarios = []

        for h in range(X_test.shape[0]):
            # Sample correlated Gaussian -> uniforms
            z = multivariate_normal.rvs(
                mean=np.zeros(self.dim),
                cov=self.corr,
                size=n_samples
            )
            u = norm.cdf(np.atleast_2d(z))

            X_h = Xc.iloc[h:h+1]
            hour_scenarios = np.zeros((n_samples, self.dim))

            # Map uniforms through quantile functions
            for i in range(self.dim):
                q_preds = np.array([m.predict(X_h)[0] for m in self.marginals[i]])
                q_preds = np.maximum.accumulate(q_preds)  # avoid quantile crossing
                hour_scenarios[:, i] = np.interp(u[:, i], self.q_levels, q_preds)

            all_scenarios.append(hour_scenarios)

        # Flatten to (n_samples, dim * T)
        return np.concatenate(all_scenarios, axis=1)