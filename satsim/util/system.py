"""Device selection and tensor boundaries for the PyTorch renderer."""
import re
from numbers import Integral
import numpy as np
import torch


def get_semantic_version(module):
    return [int(re.sub(r'\D.*$', '', v)) for v in module.__version__.split('.')]


def resolve_device(device=None):
    if device is None or str(device) == 'auto':
        return torch.device('cpu' if is_running_on_cpu() else 'cuda')
    if isinstance(device, Integral) or str(device).isdigit():
        device = 'cuda:' + str(device)
    device = torch.device(str(device))
    if device.type == 'cuda' and (
        not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()
    ):
        raise RuntimeError(f'CUDA device {device} unavailable. Install a CUDA build of PyTorch or select cpu.')
    return device


def configure_single_gpu(gpu_id, memory=None):
    device = resolve_device(gpu_id)
    if device.type == 'cuda' and memory is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(memory) * 2**20 / total), device)
    return [str(device)]


def configure_multi_gpu(gpu_ids, memory=None):
    return [configure_single_gpu(i, memory)[0] for i in gpu_ids]


def is_running_on_cpu():
    # On Windows the driver may report CUDA even when all cards are hidden.
    return not torch.cuda.is_available() or torch.cuda.device_count() == 0


def tensor(value, dtype=None, *, device=None):
    """Accept FITS byte order, reversed NumPy views and lists of device tensors."""
    if isinstance(value, np.ndarray):
        if not value.dtype.isnative or min(value.strides, default=0) < 0 or not value.flags.writeable:
            value = value.astype(value.dtype.newbyteorder('='), order='C', copy=True)
    if isinstance(value, (tuple, list)) and any(isinstance(v, (torch.Tensor, list, tuple)) for v in value):
        return torch.stack([tensor(v, dtype, device=device) for v in value])
    return torch.as_tensor(value, dtype=dtype, device=device)


def host(value):
    """Transfer to NumPy only at a CPU boundary."""
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
