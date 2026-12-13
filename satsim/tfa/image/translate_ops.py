import torch
from satsim.util.system import tensor
from .transform_ops import transform
from .utils import wrap, unwrap


def translations_to_projective_transforms(translations, name=None):
    x, y = tensor(translations, torch.float32).reshape(-1, 2).unbind(1)
    z, o = torch.zeros_like(x), torch.ones_like(x)
    return torch.stack((o, z, -x, z, o, -y, z, z), 1)


def translate(images, translations, interpolation="nearest", fill_mode="constant", name=None, fill_value=0.):
    return transform(images, translations_to_projective_transforms(translations),
                     interpolation, fill_mode, fill_value=fill_value)


def translate_xy(image, translate_to, replace):
    return unwrap(translate(wrap(image), translate_to), replace)
