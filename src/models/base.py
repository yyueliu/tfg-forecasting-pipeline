from abc import ABC, abstractmethod

class BaseModel(ABC):
    @abstractmethod
    def fit(self, X, y, X_val=None, y_val=None):
        """
        Train the model on X, y. Optional X_val/y_val enable validation-based early stopping.
        Mutates the model in-place. Returns self.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, X):
        """
        Generate predictions for X. Returns a np.ndarray of predicted values.
        Requires fit() to have been called first.
        """
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str):
        """
        Serialize the fitted model to disk at the given file path.
        Creates parent directories as needed.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str):
        """
        Deserialize a model from disk and return a ready-to-predict instance.
        """
        raise NotImplementedError
