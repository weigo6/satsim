from typing import Union, Sequence
import numpy as np
import torch

TensorLike = Union[torch.Tensor, np.ndarray, Sequence, int, float]
