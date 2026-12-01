from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


class AverageValueMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.sum = 0.0
        self.sum_sq = 0.0

    def add(self, value, n: int = 1):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        value = float(np.asarray(value).mean())
        self.n += n
        self.sum += value * n
        self.sum_sq += (value ** 2) * n

    def value(self):
        if self.n == 0:
            return 0.0, 0.0
        mean = self.sum / self.n
        variance = max(self.sum_sq / self.n - mean ** 2, 0.0)
        return mean, float(np.sqrt(variance))


class ConfusionMeter:
    def __init__(self, k: int):
        self.k = k
        self.reset()

    def reset(self):
        self._y_true = []
        self._y_pred = []

    def _to_numpy(self, value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    def add(self, predicted, target):
        predicted = self._to_numpy(predicted)
        target = self._to_numpy(target).reshape(-1)

        if predicted.ndim > 1:
            predicted = predicted.argmax(axis=1)
        else:
            predicted = predicted.reshape(-1)

        predicted = predicted.reshape(-1)
        if predicted.shape[0] != target.shape[0]:
            raise ValueError("predicted and target must have the same number of samples")

        self._y_true.extend(target.tolist())
        self._y_pred.extend(predicted.tolist())

    def value(self):
        if not self._y_true:
            return np.zeros((self.k, self.k), dtype=np.int64)
        return confusion_matrix(self._y_true, self._y_pred, labels=list(range(self.k)))

    @property
    def conf(self):
        return self.value()
