class BaseModel:
    def fit(self, X, y, X_val=None, y_val=None):
        raise NotImplementedError
    
    def predict(self, X):
        raise NotImplementedError
    
    def save(self, path: str):
        raise NotImplementedError
    
    @classmethod
    def load(cls, path: str):
        raise NotImplementedError
