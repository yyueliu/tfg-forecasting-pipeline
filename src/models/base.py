from abc import ABC, abstractmethod

class BaseModel(ABC):
    @abstractmethod
    def fit(self, X, y, X_val=None, y_val=None):
        raise NotImplementedError
    
    @abstractmethod
    def predict(self, X):
        raise NotImplementedError
    
    @abstractmethod
    def save(self, path: str):
        raise NotImplementedError
    
    @classmethod
    @abstractmethod
    def load(cls, path: str):
        raise NotImplementedError
