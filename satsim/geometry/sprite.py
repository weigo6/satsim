from astropy.io import fits
import torch
from satsim.util.system import tensor


def load_sprite_from_file(filename, normalize=True, dtype=torch.float32):
    """Load an image or sprite from file based on filename extension.
    Supported formats: FITS

    Args:
        filename: `str`, the image file name.
        normalize: `boolean`, normalize the sprite to 1. Default=True.

    Returns:
        A `Tensor`, the image, None if file type is not recognized
    """
    if filename.endswith('.fits'):

        with fits.open(filename) as hdul:
            img = tensor(hdul[0].data, dtype=dtype)

        if normalize:
            img = tensor(img / torch.sum(img), dtype)

        return img

    else:

        return None
