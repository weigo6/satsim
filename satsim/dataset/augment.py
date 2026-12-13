import copy

import numpy as np
import torch
from torch.utils.data import IterableDataset

from satsim import image_generator
from satsim.config import transform, get_spatial_osf
from satsim.io.satnet import set_frame_annotation, init_annotation
from satsim.math import signal_to_noise_ratio


class _AugmentedSatNet(IterableDataset):
    """Lazy augmentation of SatNet (HWC image, padded boxes, names) records."""

    def __init__(self, dataset, params, prob, rn, min_snr, box_pad):
        self.dataset = dataset
        self.params = params
        self.prob = prob
        self.rn = rn
        self.min_snr = min_snr
        self.box_pad = box_pad

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        for i, sample in enumerate(self.dataset):
            if worker and not isinstance(self.dataset, IterableDataset) and i % worker.num_workers != worker.id:
                continue
            if np.random.uniform() >= self.prob:
                yield sample
                continue
            image, boxes, filename, annotation = sample
            image = torch.as_tensor(image)
            boxes = torch.as_tensor(boxes, device=image.device).clone()
            config = transform(copy.deepcopy(self.params), '.')
            config.setdefault('augment', {}).setdefault('image', {})['post'] = image.squeeze(-1)
            frame = next(image_generator(config, with_meta=True, device=image.device))
            fpa = config['fpa']
            h, w = fpa['height'], fpa['width']
            osf = get_spatial_osf(config)
            anno = init_annotation('.', 0, h, w, fpa['y_fov'], fpa['x_fov'])
            snr = signal_to_noise_ratio(frame[5], image.squeeze(-1) * fpa['a2d']['gain'], self.rn)
            set_frame_annotation(anno, ['null'], h*osf, w*osf, frame[3], snr=snr, star_os_pix=frame[12])
            free = iter(torch.where(boxes[:, 4] == 0)[0])
            for obj in anno['data']['objects']:
                if max(obj['snr'], default=0) <= self.min_snr:
                    continue
                index = next(free, None)
                if index is None:
                    break
                py, px = self.box_pad / h, self.box_pad / w
                boxes[index] = boxes.new_tensor([obj['y_start']-py, obj['x_start']-px,
                                                 obj['y_end']+py, obj['x_end']+px, 1])
            yield frame[0].reshape_as(image), boxes, filename, annotation


def augment_satnet_with_satsim(dataset, augment_satsim_params, prob=0.5, rn=0, min_snr=2.0, box_pad=10):
    """Return an IterableDataset. Rendering follows the input image device."""
    return _AugmentedSatNet(dataset, augment_satsim_params, prob, rn, min_snr, box_pad)
