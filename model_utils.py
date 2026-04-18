from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np

class EnsembleModel(BaseEstimator, ClassifierMixin):
    """Weighted probability average ensemble."""
    
    def __init__(self, m1, m2, w1=0.6, w2=0.4):
        self.m1 = m1
        self.m2 = m2
        self.w1 = w1
        self.w2 = w2
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return self.w1 * self.m1.predict_proba(X) + self.w2 * self.m2.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)