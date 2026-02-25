# i feel like this could maybe be as good as realnvp with some work, but as of now it's just very slow and inaccurate
import math
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from nflows.transforms.splines import unconstrained_rational_quadratic_spline


def mlp(in_dim, out_dim, hidden=64):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim)
    )


class SplineCoupling(nn.Module):
    def __init__(self, dim, cond_dim, mask: torch.Tensor, num_bins=8, bound=15.0):
        super().__init__()
        self.register_buffer("mask", mask)
        self.num_bins = num_bins
        self.bound = bound

        n_masked = int(mask.sum().item())
        n_unmasked = dim - n_masked

        out_dim = n_unmasked * (3 * num_bins - 1)
        self.net = mlp(n_masked + cond_dim, out_dim)

    def _transform(self, x_transform, x_static, y_cond, inverse=False):
        inp = torch.cat([x_static, y_cond], dim=1)
        params = self.net(inp)
        params = params.view(x_transform.shape[0], x_transform.shape[1], 3 * self.num_bins - 1)

        unnormalized_widths = params[..., : self.num_bins]
        unnormalized_heights = params[..., self.num_bins : 2 * self.num_bins]
        unnormalized_derivatives = params[..., 2 * self.num_bins :]

        widths = F.softplus(unnormalized_widths) + 1e-4
        heights = F.softplus(unnormalized_heights) + 1e-4
        derivatives = F.softplus(unnormalized_derivatives) + 1e-4

        z_transform, log_det = unconstrained_rational_quadratic_spline(
            inputs=x_transform,
            unnormalized_widths=widths,
            unnormalized_heights=heights,
            unnormalized_derivatives=derivatives,
            inverse=inverse,
            tails="linear",
            tail_bound=self.bound,
        )
        return z_transform, log_det.sum(dim=1)

    def forward(self, x, y):
        m = self.mask.bool()
        x_a, x_b = x[:, m], x[:, ~m]
        z_b, ld = self._transform(x_b, x_a, y, inverse=False)

        z = torch.empty_like(x)
        z[:, m] = x_a
        z[:, ~m] = z_b
        return z, ld

    def inverse(self, z, y):
        m = self.mask.bool()
        z_a, z_b = z[:, m], z[:, ~m]
        x_b, ld = self._transform(z_b, z_a, y, inverse=True)

        x = torch.empty_like(z)
        x[:, m] = z_a
        x[:, ~m] = x_b
        return x, ld


class ConditionalNSF(nn.Module):
    def __init__(self, dim=4, cond_dim=0, n_blocks=6, num_bins=8, bound=15.0):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.blocks = nn.ModuleList()

        for i in range(n_blocks):
            mask = torch.tensor([1., 1., 0., 0.]) if i % 2 == 0 else torch.tensor([0., 0., 1., 1.])
            self.blocks.append(SplineCoupling(dim, cond_dim, mask, num_bins, bound))

    def forward(self, x, y):
        z = x
        log_det_total = x.new_zeros(x.shape[0])
        for b in self.blocks:
            z, ld = b(z, y)
            log_det_total += ld
        return z, log_det_total

    def inverse(self, z, y):
        x = z
        log_det_total = z.new_zeros(z.shape[0])
        for b in reversed(self.blocks):
            x, ld = b.inverse(x, y)
            log_det_total += ld
        return x, log_det_total

    def log_prob(self, x, y):
        z, log_det = self.forward(x, y)
        base_lp = -0.5 * (z ** 2).sum(dim=1) - 0.5 * self.dim * math.log(2 * math.pi)
        return base_lp + log_det

# idk why i still use this
class CondFlowDataset(Dataset):
    def __init__(self, y_df, x_df):
        self.x = torch.tensor(y_df.values, dtype=torch.float32)
        self.y = torch.tensor(x_df.values, dtype=torch.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return {"x": self.x[idx], "y": self.y[idx]}


# same as realnvp, uses gradient clipping for better stability
def train_flow(model, train_loader, test_loader=None, n_epochs=30, lr=1e-4, device="cpu", clip_max_norm=5.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)

    train_losses, val_losses = [], []

    for epoch in range(n_epochs):
        model.train()
        total_loss, n_samples = 0.0, 0

        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad()
            loss = -model.log_prob(x, y).mean()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_max_norm)
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            n_samples += x.size(0)

        train_losses.append(total_loss / max(1, n_samples))

        if test_loader is not None:
            model.eval()
            val_total, val_n = 0.0, 0
            with torch.no_grad():
                for batch in test_loader:
                    x = batch["x"].to(device)
                    y = batch["y"].to(device)
                    loss = -model.log_prob(x, y).mean()
                    val_total += loss.item() * x.size(0)
                    val_n += x.size(0)
            val_losses.append(val_total / max(1, val_n))

    return model, train_losses, val_losses


class SplineFlow:
    """
    Conditional Neural Spline Flow forecaster.

    fit(X_train, y_train, X_val=None, y_val=None)
    predict(X_test, n_samples=200, flatten=True)

    - flatten=True  -> (n_samples, dim*T)  (matches your fan-chart/evaluate code)
    - flatten=False -> (T, n_samples, dim)
    """

    def __init__(
        self,
        n_samples=1000,
        n_blocks=4,
        num_bins=8,
        bound=5.0,
        n_epochs=30,
        lr=1e-4,
        batch_size=256,
        clip_max_norm=5.0,
        device=None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.n_samples = n_samples

        self.n_blocks = n_blocks
        self.num_bins = num_bins
        self.bound = bound

        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.clip_max_norm = clip_max_norm

        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

        self.model = None
        self.dim = None
        self.cond_dim = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train_scaled = pd.DataFrame(
            self.x_scaler.fit_transform(X_train),
            index=X_train.index,
            columns=X_train.columns,
        )
        y_train_scaled = pd.DataFrame(
            self.y_scaler.fit_transform(y_train),
            index=y_train.index,
            columns=y_train.columns,
        )

        if X_val is not None and y_val is not None:
            X_val_scaled = pd.DataFrame(
                self.x_scaler.transform(X_val),
                index=X_val.index,
                columns=X_val.columns,
            )
            y_val_scaled = pd.DataFrame(
                self.y_scaler.transform(y_val),
                index=y_val.index,
                columns=y_val.columns,
            )
        else:
            X_val_scaled = y_val_scaled = None

        self.dim = y_train_scaled.shape[1]
        self.cond_dim = X_train_scaled.shape[1]

        self.model = ConditionalNSF(
            dim=self.dim,
            cond_dim=self.cond_dim,
            n_blocks=self.n_blocks,
            num_bins=self.num_bins,
            bound=self.bound,
        )

        # apparently this is a good initialization ?
        for block in self.model.blocks:
            nn.init.constant_(block.net[-1].weight, 0.0)
            nn.init.constant_(block.net[-1].bias, 0.0)

        train_ds = CondFlowDataset(y_train_scaled, X_train_scaled)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=True)

        if X_val_scaled is not None:
            val_ds = CondFlowDataset(y_val_scaled, X_val_scaled)
            val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, drop_last=False)
        else:
            val_loader = None

        self.model, self.train_losses_, self.val_losses_ = train_flow(
            self.model,
            train_loader,
            val_loader,
            n_epochs=self.n_epochs,
            lr=self.lr,
            device=self.device,
            clip_max_norm=self.clip_max_norm,
        )
        return self

    def predict(self, X_test, batch_size=64, flatten=True):
        n_samples = self.n_samples
        if self.model is None:
            raise RuntimeError("Call fit(X_train, y_train) before predict().")

        self.model.eval()

        X_test_scaled = pd.DataFrame(
            self.x_scaler.transform(X_test),
            index=X_test.index,
            columns=X_test.columns,
        )

        all_samples = []
        with torch.no_grad():
            Xc = torch.tensor(X_test_scaled.values, dtype=torch.float32).to(self.device)

            for i in range(0, Xc.shape[0], batch_size):
                batch_cond = Xc[i : i + batch_size]
                bsz = batch_cond.shape[0]

                batch_cond_rep = batch_cond.repeat_interleave(n_samples, dim=0)
                z = torch.randn(batch_cond_rep.shape[0], self.dim, device=self.device)

                samples_scaled_batch, _ = self.model.inverse(z, batch_cond_rep)
                all_samples.append(samples_scaled_batch.view(bsz, n_samples, self.dim).cpu())

        samples_scaled = torch.cat(all_samples, dim=0).numpy()  

        # inverse y scaling back to real units (same as notebook)
        T, S, D = samples_scaled.shape
        samples_real = self.y_scaler.inverse_transform(samples_scaled.reshape(-1, D)).reshape(T, S, D)

        if not flatten:
            return samples_real 

        # flatten to (nb_samples, 4*nb_hours) 
        return samples_real.transpose(1, 0, 2).reshape(S, -1)