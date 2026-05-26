"""Model wrappers for ALE compatibility."""

import numpy as np


class ProbabilityWrapper:
    """Wrap a classifier so .predict() returns predict_proba[:, 1]."""

    def __init__(self, clf):
        self.clf = clf
        self.feature_importances_ = getattr(clf, "feature_importances_", None)

    def predict(self, X):
        return self.clf.predict_proba(X)[:, 1]
