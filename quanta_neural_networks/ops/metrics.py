import math
import torch


class MeanValue:
    def __init__(self):
        self.mean = 0.0
        self.n = 0

    def __repr__(self):
        return str(self.mean)

    def __float__(self):
        return float(self.mean)

    def __coerce__(self, other):
        return float(self), other

    def __str__(self):
        return str(float(self))

    def __format__(self, format_spec):
        return f"{float(self) :{format_spec}}"

    def toJSON(self):
        return float(self)

    def reset(self):
        self.mean = 0.0
        self.n = 0

    def update(self, x):
        self.n += 1
        self.mean += (x - self.mean) / self.n


class PSNR:
    def __init__(self, max_value: float = 1.0):
        self.max_value = max_value
        self.sum_squared_error = 0.0
        self.num_squared_error = 0

    def __call__(self, pred, true) -> torch.Tensor:
        return self._compute_psnr(((pred - true) ** 2).mean())

    def compute(self):
        return self._compute_psnr(self.sum_squared_error / self.num_squared_error)

    def compute_and_reset(self):
        result = self.compute()
        self.reset()
        return result

    def reset(self):
        self.sum_squared_error = 0.0
        self.num_squared_error = 0

    def update(self, pred, true):
        squared_error = (pred - true) ** 2
        self.sum_squared_error += squared_error.mean()
        self.num_squared_error += squared_error.numel()

    def _compute_psnr(self, mse):
        return 20.0 * math.log10(self.max_value) - 10.0 * torch.log10(mse)
