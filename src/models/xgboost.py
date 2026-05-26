import os
import joblib
import numpy as np
import xgboost as xgb

from src.models.base import BaseModel

class XGBoost(BaseModel):
    """
    XGBoost regressor wrapped in the BaseModel interface.

    early_stopping_rounds is stored separately and applied only when
    validation data is provided, avoiding the ValueError that XGBoost
    raises when early_stopping_rounds is set but no eval_set is given.
    """

    def __init__(self, seed: int = 42, **hparams):
        # Pull early_stopping_rounds out before passing the rest to XGBRegressor.
        self._early_stopping_rounds = hparams.pop("early_stopping_rounds", None)
        self.model = xgb.XGBRegressor(
            random_state=seed,
            n_jobs=1,
            verbosity=0,
            **hparams,
        )

    def fit(self, X, y, X_val=None, y_val=None):
        # Determinism via random_state=seed and n_jobs=1 set at construction
        X = np.asarray(X)
        y = np.asarray(y)

        use_early_stopping = (
            X_val is not None
            and y_val is not None
            and self._early_stopping_rounds is not None
        )

        if use_early_stopping:
            self.model.set_params(early_stopping_rounds=self._early_stopping_rounds)
            self.model.fit(
                X, y,
                eval_set=[(np.asarray(X_val), np.asarray(y_val))],
                verbose=False,
            )
        else:
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X, y, verbose=False)

        return self
    
    def predict(self, X):
        return self.model.predict(np.asarray(X)).astype(np.float64)
    
    def save(self, path: str):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        joblib.dump(
            {"model": self.model, "early_stopping_rounds": self._early_stopping_rounds},
            path,
        )

    @classmethod
    def load(cls, path: str):
        data = joblib.load(path)
        instance = cls()
        instance.model = data["model"]
        instance._early_stopping_rounds = data["early_stopping_rounds"]
        return instance