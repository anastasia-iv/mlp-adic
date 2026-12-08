import numpy as np


class TrainNormalizer:
    def __init__(self, mode='standard'):
        if mode not in ('standard', 'raw', 'rms'):
            raise ValueError('normalization must be standard/raw/rms')
        self.mode = mode
        self.count = 0

    def fit(self, examples):
        if self.count:
            raise ValueError('normalizer is immutable after fit')
        total = square = None
        for features, split in examples:
            if split != 'train':
                raise ValueError('normalization fitting accepts only train')
            x = np.asarray(features, dtype=np.float64)
            if total is None:
                total, square = np.zeros(x.shape[-1]), np.zeros(x.shape[-1])
            total += x.sum(0)
            square += (x*x).sum(0)
            self.count += len(x)
        if not self.count:
            raise ValueError('empty training features')
        self.mean = total/self.count
        self.std = np.sqrt(np.maximum(square/self.count-self.mean**2, 1e-12))
        return self

    def transform(self, features):
        if not self.count:
            raise ValueError('fit train normalization first')
        x = np.asarray(features, dtype=np.float64)
        if self.mode == 'standard':
            x = (x-self.mean)/self.std
        elif self.mode == 'rms':
            x = x/np.sqrt(np.maximum(np.mean(x*x, axis=-1, keepdims=True), 1e-12))
        return x.astype(np.float32)

    def state(self):
        return {'mode': self.mode, 'count': self.count, 'mean': self.mean.tolist(), 'std': self.std.tolist()}

    @classmethod
    def from_state(cls, state):
        result = cls(state['mode'])
        result.count = state['count']
        result.mean, result.std = np.array(state['mean']), np.array(state['std'])
        return result
