import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from src.models.base import BaseModel
from src.utils.reproducibility import set_global_seed

class _LSTMNet(nn.Module):
    """
    One LSTM layer followed by a scalar linear readout.
    """

    def __init__(self, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        ## nn.LSTM dropout only applies between stacked layers
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        # Use the last time step as the sequence summary
        return self.fc(out[:, -1, :]).squeeze(-1)
    
class LSTMModel(BaseModel):
    """
    Univariate LSTM for first-differenced price forecasting.
    """

    def __init__(
            self,
            hidden_size: int = 64,
            num_layers: int = 1,
            dropout: float = 0.0,
            learning_rate: float = 1e-3,
            batch_size: int = 32,
            epochs: int = 60,
            early_stopping_patience: int = 15,
            log_every: int = 10,
            seed: int = 42,
            device: str = "cpu",
    ):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.early_stopping_patience = early_stopping_patience
        self.log_every = log_every
        self.seed = seed
        self.device = torch.device(device)
        self._net = None
        self._x_scaler = None
        self._y_scaler = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        set_global_seed(self.seed)
        torch.set_num_threads(1)

        X_train = np.asarray(X_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)

        # Scalers are fit only on training data and applied consistently to val/test
        self._x_scaler = StandardScaler()
        self._y_scaler = StandardScaler()
        X_s = self._x_scaler.fit_transform(X_train)
        y_s = self._y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val = np.asarray(X_val, dtype=np.float64)
            y_val = np.asarray(y_val, dtype=np.float64)
            Xv = torch.tensor(
                self._x_scaler.transform(X_val), dtype=torch.float32
            ).unsqueeze(-1).to(self.device)
            yv = torch.tensor(
                self._y_scaler.transform(y_val.reshape(-1, 1)).ravel(),
                dtype=torch.float32,
            ).to(self.device)

        self._net = _LSTMNet(self.hidden_size, self.num_layers, self.dropout).to(self.device)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        Xt = torch.tensor(X_s, dtype=torch.float32).unsqueeze(-1).to(self.device)
        yt = torch.tensor(y_s, dtype=torch.float32).to(self.device)

        # Fixed generator pins the shuffle order across runs with the same seed
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(Xt, yt),
            batch_size=self.batch_size,
            shuffle=True,
            generator=gen,
        )

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            self._net.train()
            running = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self._net(xb), yb)
                loss.backward()
                optimizer.step()
                running += loss.item() * xb.size(0)
            train_loss = running / len(Xt)

            if has_val:
                self._net.eval()
                with torch.no_grad():
                    val_loss = criterion(self._net(Xv), yv).item()
                
                if epoch % self.log_every == 0:
                    print(
                        f"Epoch {epoch}/{self.epochs} "
                        f"- train loss: {train_loss:.6f} "
                        f"- val_loss: {val_loss:.6f} "
                    )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in self._net.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.early_stopping_patience:
                        print(
                            f"Early stopping at epoch {epoch} "
                            f"(best val_loss: {best_val_loss:.6f})"
                        )
                        break
            else:
                if epoch % self.log_every == 0:
                    print(f"Epoch {epoch}/{self.epochs} - train_loss: {train_loss:.6f}")

        if best_state is not None:
            self._net.load_state_dict(best_state)

        return self
    
    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        Xt = torch.tensor(
            self._x_scaler.transform(X), dtype=torch.float32
        ).unsqueeze(-1).to(self.device)
        self._net.eval()
        with torch.no_grad():
            pred_s = self._net(Xt).cpu().numpy()
        return(
            self._y_scaler.inverse_transform(pred_s.reshape(-1, 1))
            .ravel()
            .astype(np.float64)
        )
    
    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "hparams": {
                    "hidden_size": self.hidden_size,
                    "num_layers": self.num_layers,
                    "dropout": self.dropout,
                    "learning_rate": self.learning_rate,
                    "batch_size": self.batch_size,
                    "epochs": self.epochs,
                    "early_stopping_patience": self.early_stopping_patience,
                    "log_every": self.log_every,
                    "seed": self.seed,
                    "device": str(self.device),
                },
                "state_dict": self._net.state_dict(),
                "x_scaler": self._x_scaler,
                "y_scaler": self._y_scaler,
            },
            path,
        )

    @classmethod
    def load(cls, path: str):
        data = torch.load(path, map_location="cpu", weights_only=False)
        instance = cls(**data["hparams"])
        instance._net = _LSTMNet(
            instance.hidden_size, instance.num_layers, instance.dropout
        ).to(instance.device)
        instance._net.load_state_dict(data["state_dict"])
        instance._net.eval()
        instance._x_scaler = data["x_scaler"]
        instance._y_scaler = data["y_scaler"]
        return instance