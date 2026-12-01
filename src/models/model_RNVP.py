import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from pathlib import Path
from typing import List, Optional
import joblib

# ── Model components ─────────────────────────────────────────────────────────

class ConditionalConditionerNetwork(nn.Module):
    def __init__(self, context_dim: int, input_dim: int, output_dim: int, hidden_size: int = 4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(context_dim + input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim * 2),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor):
        out = self.network(torch.cat([x, context], dim=-1))
        s, t = out.chunk(2, dim=-1)
        return s, t


class ConditionalAffineCouplingLayer(nn.Module):
    def __init__(self, input_dim: int, context_dim: int, mask: torch.Tensor, hidden_size: int = 4):
        super().__init__()
        self.register_buffer("mask", mask)
        fixed_dim = int(mask.sum().item())
        transformed_dim = input_dim - fixed_dim
        self.conditioner = ConditionalConditionerNetwork(
            context_dim=context_dim, input_dim=fixed_dim, output_dim=transformed_dim,
            hidden_size=hidden_size,
        )

    def forward(self, y: torch.Tensor, x: torch.Tensor):
        y1 = y[:, self.mask.bool()]
        y2 = y[:, ~self.mask.bool()]
        s, t = self.conditioner(y1, x)
        s = torch.tanh(s)
        z2 = y2 * torch.exp(s) + t
        z = torch.zeros_like(y)
        z[:, self.mask.bool()] = y1
        z[:, ~self.mask.bool()] = z2
        return z, s.sum(dim=-1)

    def inverse(self, z: torch.Tensor, x: torch.Tensor):
        z1 = z[:, self.mask.bool()]
        z2 = z[:, ~self.mask.bool()]
        s, t = self.conditioner(z1, x)
        s = torch.tanh(s)
        y2 = (z2 - t) * torch.exp(-s)
        y = torch.zeros_like(z)
        y[:, self.mask.bool()] = z1
        y[:, ~self.mask.bool()] = y2
        return y


class ConditionalRealNVP(nn.Module):
    def __init__(self, target_dim: int, context_dim: int, n_layers: int = 4, hidden_size: int = 4):
        super().__init__()
        self.target_dim = target_dim
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            mask = torch.zeros(target_dim)
            if i % 2 == 0:
                mask[0::2] = 1
            else:
                mask[1::2] = 1
            self.layers.append(
                ConditionalAffineCouplingLayer(target_dim, context_dim, mask, hidden_size=hidden_size)
            )
        self.register_buffer("base_mean", torch.zeros(target_dim))
        self.register_buffer("base_std", torch.ones(target_dim))

    def forward(self, y: torch.Tensor, x: torch.Tensor):
        z = y
        log_det = torch.zeros(y.shape[0], device=y.device)
        for layer in self.layers:
            z, ld = layer(z, x)
            log_det += ld
        log_prob_z = torch.distributions.Normal(self.base_mean, self.base_std).log_prob(z).sum(-1)
        return z, log_prob_z + log_det

    def inverse(self, z: torch.Tensor, x: torch.Tensor):
        y = z
        for layer in reversed(self.layers):
            y = layer.inverse(y, x)
        return y

    def log_prob(self, y: torch.Tensor, x: torch.Tensor):
        _, lp = self.forward(y, x)
        return lp

    def sample(self, x: torch.Tensor, n_samples: int):
        n_row = x.shape[0]
        x_exp = x.repeat_interleave(n_samples, dim=0)
        z = torch.randn(n_row * n_samples, self.target_dim, device=x.device)
        y = self.inverse(z, x_exp)
        return y.view(n_row, n_samples, self.target_dim).permute(0, 2, 1)


# ── User-facing wrapper ─────────────────────────────────────────────────────

class ConditionalFlowEstimator:
    """
    Conditional density estimator wrapping a Real NVP normalizing flow.

    Parameters
    ----------
    select_columns : list[str]
        Column names to select from X as conditioning features.
    scale_x : bool, default True
        If True, apply RobustScaler to the selected X columns.
    scale_y : bool, default True
        If True, apply RobustScaler to Y before training and
        inverse-transform samples back to the original scale.
    n_layers : int, default 4
        Number of affine coupling layers.
    hidden_size : int, default 4
        Number of neurons per hidden layer in conditioner networks.

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> X = pd.DataFrame({"a": np.random.randn(200), "b": np.random.randn(200), "c": np.random.randn(200)})
    >>> Y = pd.DataFrame({"y1": np.sin(X["a"]) + 0.1*np.random.randn(200),
    ...                    "y2": X["b"]**2    + 0.1*np.random.randn(200)})
    >>> est = ConditionalFlowEstimator(select_columns=["a", "b"])
    >>> est.train(X, Y, n_epoch=500, lr=1e-3)
    >>> est.train(X, Y, n_epoch=200, lr=1e-4)   # fine-tune
    >>> samples = est.sample(X, n_samples=50)
    >>> samples.shape   # (200, 2, 50)
    """

    def __init__(
        self,
        select_columns: List[str],
        scale_x: bool = True,
        scale_y: bool = True,
        n_layers: int = 4,
        hidden_size: int = 4,
    ):
        self.select_columns = select_columns
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.n_layers = n_layers
        self.hidden_size = hidden_size

        self.model: Optional[ConditionalRealNVP] = None
        self.x_scaler: Optional[RobustScaler] = None
        self.y_scaler: Optional[RobustScaler] = None
        self.target_columns: Optional[List[str]] = None

    # ── internal helpers ─────────────────────────────────────────────────

    def _prepare_x(self, X: pd.DataFrame, fit: bool = False) -> torch.Tensor:
        """Select columns, optionally fit/transform with RobustScaler."""
        arr = X[self.select_columns].values.astype(np.float32)
        if self.scale_x:
            if fit:
                self.x_scaler = RobustScaler()
                arr = self.x_scaler.fit_transform(arr).astype(np.float32)
            else:
                arr = self.x_scaler.transform(arr).astype(np.float32)
        return torch.tensor(arr)

    def _prepare_y(self, Y: pd.DataFrame, fit: bool = False) -> torch.Tensor:
        """Optionally fit/transform Y with RobustScaler."""
        arr = Y.values.astype(np.float32)
        if self.scale_y:
            if fit:
                self.y_scaler = RobustScaler()
                arr = self.y_scaler.fit_transform(arr).astype(np.float32)
            else:
                arr = self.y_scaler.transform(arr).astype(np.float32)
        return torch.tensor(arr)

    def _inverse_y(self, arr: np.ndarray) -> np.ndarray:
        """Inverse-transform Y back to original scale."""
        if self.scale_y and self.y_scaler is not None:
            return self.y_scaler.inverse_transform(arr)
        return arr

    # ── public API ───────────────────────────────────────────────────────

    def train(self, X: pd.DataFrame, Y: pd.DataFrame, **kwargs):
        """
        Train the conditional flow on Y given X[select_columns].

        Can be called multiple times for fine-tuning with different
        hyperparameters (e.g. decaying learning rate)::

            est.train(X, Y, n_epoch=500, lr=1e-3)
            est.train(X, Y, n_epoch=200, lr=1e-4)

        Parameters
        ----------
        X : pd.DataFrame of shape (n_row, ≥ len(select_columns))
        Y : pd.DataFrame of shape (n_row, n_target)
        **kwargs
            Per-call overrides for n_epoch/n_epochs, lr, batch_size,
            n_layers, verbose, print_every.
        """
        # ── resolve per-call overrides ───────────────────────────────
        n_epochs = kwargs.get("n_epochs", kwargs.get("n_epoch", 1000))
        lr = kwargs.get("lr", 1e-3)
        batch_size = kwargs.get("batch_size", 64)
        verbose = kwargs.get("verbose", True)
        print_every = kwargs.get("print_every", 100)
        # Architecture overrides only apply on the first call (when the
        # model is built). Ignored on fine-tuning calls because you can't
        # change the number of layers of an already-trained network.
        n_layers = kwargs.get("n_layers", self.n_layers)
        hidden_size = kwargs.get("hidden_size", self.hidden_size)

        self.target_columns = list(Y.columns)

        # Fit scalers only on the first call; reuse on subsequent calls
        first_call = self.model is None
        x_tensor = self._prepare_x(X, fit=first_call)
        y_tensor = self._prepare_y(Y, fit=first_call)

        n_target = y_tensor.shape[1]
        n_input = x_tensor.shape[1]
        n_row = x_tensor.shape[0]

        # Build model only on the first call; reuse for fine-tuning
        if self.model is None:
            # Persist the architecture actually used so save()/load() is accurate
            self.n_layers = n_layers
            self.hidden_size = hidden_size
            self.model = ConditionalRealNVP(
                target_dim=n_target,
                context_dim=n_input,
                n_layers=n_layers,
                hidden_size=hidden_size,
            )

        # Fresh optimiser each call so lr override takes effect
        optimiser = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.model.train()
        for epoch in range(n_epochs):
            indices = torch.randperm(n_row)
            epoch_loss = 0.0
            n_batches = 0

            for i in range(0, n_row, batch_size):
                batch_idx = indices[i : i + batch_size]
                x_batch = x_tensor[batch_idx]
                y_batch = y_tensor[batch_idx]

                optimiser.zero_grad()
                loss = -self.model.log_prob(y_batch, x_batch).mean()
                loss.backward()
                optimiser.step()

                epoch_loss += loss.item()
                n_batches += 1

            if verbose and (epoch + 1) % print_every == 0:
                avg = epoch_loss / n_batches
                print(f"Epoch {epoch + 1:4d}/{n_epochs} | NLL: {avg:.4f}")

    def sample(self, X: pd.DataFrame, n_samples: int) -> np.ndarray:
        """
        Sample from the learned conditional distribution p(Y | X).

        Parameters
        ----------
        X : pd.DataFrame of shape (n_row, ≥ len(select_columns))
        n_samples : int
            Number of samples per row.

        Returns
        -------
        np.ndarray of shape (n_row, n_target, n_samples)
            Samples in the **original Y scale** (inverse-transformed if scaler was used).
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Call .train(X, Y) first.")

        x_tensor = self._prepare_x(X, fit=False)

        self.model.eval()
        with torch.no_grad():
            # raw_samples shape: (n_row, n_target, n_samples)
            raw_samples = self.model.sample(x_tensor, n_samples=n_samples)

        # Inverse-transform each sample back to original Y scale
        n_row, n_target, _ = raw_samples.shape
        samples_np = raw_samples.numpy()

        if self.scale_y and self.y_scaler is not None:
            # Reshape to (n_row * n_samples, n_target) for inverse_transform
            flat = samples_np.transpose(0, 2, 1).reshape(-1, n_target)
            flat_inv = self.y_scaler.inverse_transform(flat).astype(np.float32)
            samples_np = flat_inv.reshape(n_row, n_samples, n_target).transpose(0, 2, 1)

        return samples_np

    def log_prob(self, X: pd.DataFrame, Y: pd.DataFrame) -> np.ndarray:
        """
        Compute log p(Y | X) for each row.

        Parameters
        ----------
        X : pd.DataFrame of shape (n_row, ≥ len(select_columns))
        Y : pd.DataFrame of shape (n_row, n_target)

        Returns
        -------
        np.ndarray of shape (n_row,)
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Call .train(X, Y) first.")

        x_tensor = self._prepare_x(X, fit=False)
        y_tensor = self._prepare_y(Y, fit=False)

        self.model.eval()
        with torch.no_grad():
            lp = self.model.log_prob(y_tensor, x_tensor)
        return lp.numpy()
    
        # ── persistence ──────────────────────────────────────────────────────
 
    def save(self, path: str | Path) -> None:
        """
        Save the estimator (model weights, scalers, metadata) to a file.
 
        Parameters
        ----------
        path : str or Path
            Destination file path (e.g. ``"my_model.joblib"``).
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Call .train(X, Y) first.")
 
        state = {
            # model architecture params
            "select_columns": self.select_columns,
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "n_layers": self.n_layers,
            "hidden_size": self.hidden_size,
            "target_columns": self.target_columns,
            # model weights (moved to CPU numpy for portability)
            "model_state_dict": {
                k: v.cpu().numpy() for k, v in self.model.state_dict().items()
            },
            "target_dim": self.model.target_dim,
            "context_dim": len(self.select_columns),
            # scalers
            "x_scaler": self.x_scaler,
            "y_scaler": self.y_scaler,
        }
        joblib.dump(state, path, compress=3)
 
    @classmethod
    def load(cls, path: str | Path) -> "ConditionalFlowEstimator":
        """
        Load a previously saved estimator.
 
        Parameters
        ----------
        path : str or Path
            Path to the saved file.
 
        Returns
        -------
        ConditionalFlowEstimator
            Ready-to-use estimator (can sample, compute log_prob, or
            fine-tune with another ``.train()`` call).
        """
        state = joblib.load(path)
 
        est = cls(
            select_columns=state["select_columns"],
            scale_x=state["scale_x"],
            scale_y=state["scale_y"],
            n_layers=state["n_layers"],
            hidden_size=state["hidden_size"],
        )
        est.target_columns = state["target_columns"]
        est.x_scaler = state["x_scaler"]
        est.y_scaler = state["y_scaler"]
 
        est.model = ConditionalRealNVP(
            target_dim=state["target_dim"],
            context_dim=state["context_dim"],
            n_layers=state["n_layers"],
            hidden_size=state["hidden_size"],
        )
        # Convert numpy arrays back to tensors
        model_state = {
            k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
            for k, v in state["model_state_dict"].items()
        }
        est.model.load_state_dict(model_state)
        est.model.eval()
 
        return est