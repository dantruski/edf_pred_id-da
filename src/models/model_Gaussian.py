"""
Gaussian Regression with a fully-connected neural network backend.

The network outputs the parameters of a multivariate normal distribution:
  - mean vector  (n_target neurons, no activation)
  - lower-triangular Cholesky factor  (n_tril neurons, softplus activation)

Trained by maximising the log-likelihood via TensorFlow Probability.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_probability as tfp
from sklearn.preprocessing import RobustScaler
import json, pickle
from pathlib import Path

tfd = tfp.distributions


class GaussianRegressionNN:
    """
    Multivariate Gaussian regression backed by a fully-connected NN.

    Parameters
    ----------
    scaler_x : bool   – fit a RobustScaler on X during training
    scaler_y : bool   – fit a RobustScaler on Y during training
    col      : list   – column names / indices to select from X
    n_hidden : int    – number of hidden layers
    n_neuro  : int    – neurons per hidden layer

    Usage
    -----
    >>> obj = GaussianRegressionNN(scaler_x=True, scaler_y=True,
    ...                            col=["x1","x2"], n_hidden=1, n_neuro=32)
    >>> obj.fit(X, Y, epoch=100, lr=1e-3, print_every=25)
    >>> obj.fit(X, Y, epoch=50,  lr=1e-4, print_every=10)   # fine-tune
    >>> obj.save("model_dir")
    >>> obj.load("model_dir")
    >>> samples = obj.sample(X, n_sample=500)   # (n_row, n_target, n_sample)
    """

    # ------------------------------------------------------------------ #
    #  Construction                                                       #
    # ------------------------------------------------------------------ #

    def __init__(self, scaler_x=True, scaler_y=True, col=None,
                 n_hidden=1, n_neuro=32):
        self.use_scaler_x = scaler_x
        self.use_scaler_y = scaler_y
        self.col = col
        self.n_hidden = n_hidden
        self.n_neuro = n_neuro

        # set during fit()
        self.x_scaler = None
        self.y_scaler = None
        self._model = None
        self.n_target = None
        self.n_input = None
        self._fitted = False

    # ------------------------------------------------------------------ #
    #  Private helpers                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _n_tril(d: int) -> int:
        """Number of elements in a d×d lower-triangular matrix."""
        return d * (d + 1) // 2

    def _build_model(self, n_input: int, n_target: int) -> tf.keras.Model:
        """
        Two-head network:
          head 1 → mean     (n_target neurons, linear activation)
          head 2 → cov_tril (n_tril  neurons, softplus activation)

        All elements of the lower-triangular Cholesky factor go through
        softplus to ensure strict positivity.
        """
        n_cov  = self._n_tril(n_target)
        inputs = tf.keras.Input(shape=(n_input,), name="features")

        h = inputs
        for i in range(self.n_hidden):
            h = tf.keras.layers.Dense(self.n_neuro, activation="tanh",
                                      name=f"hidden_{i}")(h)

        mean_out = tf.keras.layers.Dense(
            n_target, activation=None, name="mean")(h)
        cov_out  = tf.keras.layers.Dense(
            n_cov, activation="softplus", name="cov_tril")(h)

        return tf.keras.Model(inputs=inputs, outputs=[mean_out, cov_out])

    @staticmethod
    def _make_dist(mean, cov_params):
        """Assemble MultivariateNormalTriL from network outputs."""
        scale_tril = tfp.math.fill_triangular(cov_params)
        return tfd.MultivariateNormalTriL(loc=mean, scale_tril=scale_tril)

    @staticmethod
    def _nll(y_true, mean, cov_params):
        """Negative log-likelihood loss."""
        dist = GaussianRegressionNN._make_dist(mean, cov_params)
        return -tf.reduce_mean(dist.log_prob(y_true))

    # ── data helpers ──────────────────────────────────────────

    def _select_cols(self, X):
        """Return X[col] as a float32 numpy array."""
        if self.col is not None:
            if isinstance(X, pd.DataFrame):
                return X[self.col].values.astype(np.float32)
            else:
                return np.asarray(X)[:, self.col].astype(np.float32)
        if isinstance(X, pd.DataFrame):
            return X.values.astype(np.float32)
        return np.asarray(X, dtype=np.float32)

    def _transform_x(self, X):
        """Select columns then optionally scale."""
        X_sel = self._select_cols(X)
        if self.use_scaler_x and self.x_scaler is not None:
            X_sel = self.x_scaler.transform(X_sel).astype(np.float32)
        return X_sel

    def _to_y_array(self, Y):
        """Convert Y to float32 numpy array."""
        if isinstance(Y, pd.DataFrame):
            return Y.values.astype(np.float32)
        return np.asarray(Y, dtype=np.float32)

    def _inverse_y(self, Y_scaled):
        """Inverse-transform Y if a scaler is active."""
        if self.use_scaler_y and self.y_scaler is not None:
            return self.y_scaler.inverse_transform(Y_scaled)
        return Y_scaled

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Call .fit() before using this method.")

    # ------------------------------------------------------------------ #
    #  fit                                                                #
    # ------------------------------------------------------------------ #

    def fit(self, X, Y, epoch=100, lr=1e-3, print_every=25):
        """
        Fit (or continue fitting) the model by maximising log-likelihood.

        Calling fit() a second time with a different lr allows fine-tuning
        without resetting the weights.

        Parameters
        ----------
        X : DataFrame or ndarray  (n_row, n_predictor)
        Y : DataFrame or ndarray  (n_row, n_target)
        epoch      : int   – training epochs
        lr         : float – learning rate for Adam
        print_every: int   – print loss every N epochs (0 = silent)
        """
        X_sel = self._select_cols(X)
        Y_arr = self._to_y_array(Y)
        self.n_target = Y_arr.shape[1]
        self.n_input  = X_sel.shape[1]

        # Fit scalers only on the FIRST call
        if not self._fitted:
            if self.use_scaler_x:
                self.x_scaler = RobustScaler().fit(X_sel)
            if self.use_scaler_y:
                self.y_scaler = RobustScaler().fit(Y_arr)

        # Apply scaling
        X_train = (self.x_scaler.transform(X_sel).astype(np.float32)
                   if self.use_scaler_x else X_sel)
        Y_train = (self.y_scaler.transform(Y_arr).astype(np.float32)
                   if self.use_scaler_y else Y_arr)

        # Build network only on the FIRST call
        if self._model is None:
            self._model = self._build_model(self.n_input, self.n_target)

        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

        X_tf = tf.constant(X_train)
        Y_tf = tf.constant(Y_train)

        @tf.function
        def train_step():
            with tf.GradientTape() as tape:
                mean, cov = self._model(X_tf, training=True)
                loss = GaussianRegressionNN._nll(Y_tf, mean, cov)
            grads = tape.gradient(loss, self._model.trainable_variables)
            optimizer.apply_gradients(zip(grads, self._model.trainable_variables))
            return loss

        for ep in range(1, epoch + 1):
            loss = train_step()
            if print_every > 0 and (ep % print_every == 0 or ep == 1):
                print(f"Epoch {ep:>5d}/{epoch}  NLL = {loss.numpy():.6f}")

        self._fitted = True

    # ------------------------------------------------------------------ #
    #  sample                                                             #
    # ------------------------------------------------------------------ #

    def sample(self, X, n_sample=1):
        """
        Draw samples from the fitted conditional distribution.

        Parameters
        ----------
        X : DataFrame or ndarray  (n_row, n_predictor)
        n_sample : int

        Returns
        -------
        ndarray of shape (n_row, n_target, n_sample)
        """
        self._check_fitted()

        X_in = self._transform_x(X)
        mean, cov = self._model(tf.constant(X_in), training=False)
        dist = self._make_dist(mean, cov)

        # dist.sample(n) → (n_sample, n_row, n_target)
        raw = dist.sample(n_sample).numpy()

        # Inverse-scale each sample → (n_row, n_target, n_sample)
        n_row = X_in.shape[0]
        out = np.empty((n_row, self.n_target, n_sample), dtype=np.float32)
        for s in range(n_sample):
            out[:, :, s] = self._inverse_y(raw[s])

        return out

    # ------------------------------------------------------------------ #
    #  predict_mean (convenience)                                         #
    # ------------------------------------------------------------------ #

    def predict_mean(self, X):
        """Return the predicted mean (inverse-scaled).  Shape (n_row, n_target)."""
        self._check_fitted()
        X_in = self._transform_x(X)
        mean, _ = self._model(tf.constant(X_in), training=False)
        return self._inverse_y(mean.numpy())

    # ------------------------------------------------------------------ #
    #  get_distribution_params                                            #
    # ------------------------------------------------------------------ #

    def get_distribution_params(self, X):
        """
        Return predicted Gaussian parameters (in scaled space).

        Returns
        -------
        mean       : ndarray  (n_row, n_target)
        scale_tril : ndarray  (n_row, n_target, n_target)
        """
        self._check_fitted()
        X_in = self._transform_x(X)
        mean, cov = self._model(tf.constant(X_in), training=False)
        scale_tril = tfp.math.fill_triangular(cov).numpy()
        return mean.numpy(), scale_tril

    # ------------------------------------------------------------------ #
    #  save / load                                                        #
    # ------------------------------------------------------------------ #

    def save(self, filepath):
        """
        Save weights + scalers + config to a directory.

        Creates:
          - keras_model.keras
          - config.json
          - scalers.pkl
        """
        self._check_fitted()

        path = Path(filepath)
        path.mkdir(parents=True, exist_ok=True)

        # 1. Keras model
        self._model.save(str(path / "keras_model.keras"))

        # 2. Scalers
        with open(path / "scalers.pkl", "wb") as f:
            pickle.dump({
                "x_scaler": self.x_scaler,
                "y_scaler": self.y_scaler,
            }, f)

        # 3. Config
        col_ser = (self.col.tolist()
                   if isinstance(self.col, np.ndarray) else self.col)
        cfg = {
            "use_scaler_x": self.use_scaler_x,
            "use_scaler_y": self.use_scaler_y,
            "col": col_ser,
            "n_hidden": self.n_hidden,
            "n_neuro": self.n_neuro,
            "n_target": self.n_target,
            "n_input": self.n_input,
        }
        with open(path / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)

        print(f"Model saved to {path}")

    def load(self, filepath):
        """Load a previously saved model."""
        path = Path(filepath)

        with open(path / "config.json") as f:
            cfg = json.load(f)

        self.use_scaler_x = cfg["use_scaler_x"]
        self.use_scaler_y = cfg["use_scaler_y"]
        self.col      = cfg["col"]
        self.n_hidden = cfg["n_hidden"]
        self.n_neuro  = cfg["n_neuro"]
        self.n_target = cfg["n_target"]
        self.n_input  = cfg["n_input"]

        with open(path / "scalers.pkl", "rb") as f:
            scalers = pickle.load(f)
        self.x_scaler = scalers["x_scaler"]
        self.y_scaler = scalers["y_scaler"]

        self._model = tf.keras.models.load_model(str(path / "keras_model.keras"))

        self._fitted = True
        print(f"Model loaded from {path}")


