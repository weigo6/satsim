# SatSim for PyTorch — DRO integration

[中文项目说明](README.zh-CN.md) · [Windows GPU 快速开始与实测结果](WINDOWS_PYTORCH.md)

This port migrates the optical rendering pipeline of [SatSim 0.27.2](https://github.com/ssc-ai/satsim/tree/6e15f7a8bf067a963b5101cf0c52e55116d2dda3) from TensorFlow to PyTorch for CPU and NVIDIA CUDA. Install this checkout in a dedicated virtual environment.

## Using the `dro-pytorch` branch with DRO

This branch builds on `pytorch` and exposes `satsim.DRO_API = 1` for the DRO Unity adapter. This repository contains the Python engine. The camera panel, sequence scheduler and `exposure.py` launcher live in the separate DRO project.

1. Follow the [installation guide](docs/installation.md) and install this checkout in the Python environment you will select in DRO. With an editable install, keep this checkout on `dro-pytorch` while using DRO.
2. In the SatSim camera panel, select that environment and the SSTRC7 catalog, then validate and apply the CPU or CUDA settings. The [DRO setup and output guide](docs/dro_pytorch.md) covers sequence settings, grouped images and recovery.
3. To omit individual star labels from JSON while keeping star masks, set `sim.save_star_annotations` to `false`, enable `sim.save_segmentation` and keep a numeric `sim.star_annotation_threshold`. Omitting the new switch preserves the original threshold-based behavior.

Run `python -m pytest -q tests/test_torch_backend.py` to check the engine. The optional [DRO integration script](benchmarks/dro_integration.py) also requires the local Unity project, historical camera snapshots and a CUDA device for its GPU runs. Check the paths and sequence IDs in the script before running it.

Upstream release notice

> **SatSim source code was developed under contract with AFRL/RDSM, and is approved for public release under Public Affairs release approval #AFRL-2022-1116.**

SatSim is a GPU-accelerated synthetic data generation engine for space domain awareness scenes. It renders electro-optical imagery of resident space objects (RSOs), produces labels and metadata for detection workflows, and includes analytical RADAR and passive-RF paths for measurement simulation. Configurations are plain JSON or YAML, so a single scenario can be fixed, procedurally sampled, or generated from Python functions.

![Real and SatSim-generated rate-track imagery](docs/images/satsim-real-vs-synthetic.jpg)
_Real Raven rate-track imagery and a SatSim-rendered counterpart, adapted from the public SatSim SPIE Defense + Commercial Sensing paper._


![PANDORA wide-field synthetic imagery](docs/images/satsim-pandora-wide-field.jpg)
_Synthetic PANDORA wide-field imagery generated for sensor modeling, adapted from the same paper._


## What SatSim Does

- Renders stars, RSOs, point-spread functions, sky background, dark current, shot noise, read noise, pixel response, bias, and analog-to-digital conversion.
- Supports fast 2D image-plane targets and 3D astrometric geometry using TLE/SGP4, two-body state vectors, ephemerides, great-circle tracks, and angles-only observations.
- Models Gaussian and POPPY physical-optics PSFs, optional turbulence, tiled rendering for large images, FITS compression, segmentation masks, and ground-truth planes.
- Adds environmental effects including skyglow, moonlight, twilight, daytime sky brightness, and procedural cloud attenuation and glow.
- Generates nominal, RPO, breakup, collision, Monte Carlo, and sensor-variation scenarios through `$sample`, `$generator`, `$function`, `$pipeline`, `$compound`, `$ref`, and `$import`.
- Writes SatNet-style annotations, FITS image frames, annotated JPEGs, APNG movies, CZML visualizations, analytical EO observations, RADAR observations, and passive-RF TDOA/FDOA observations.
- Can augment PyTorch datasets by injecting synthetic targets into real imagery during training.

## Quick Start

Install this checkout in a virtual environment. See [installation](docs/installation.md)
for the tested NVIDIA build and PowerShell commands. The upstream PyPI release
uses a different backend.

~~~bash
python -m pip install -e .
satsim run --device auto --output_dir output tests/config_static.json
~~~

Use SatSim from Python:

```python
from satsim import gen_multi, load_json

ssp = load_json("tests/config_static.json")
ssp["sim"]["samples"] = 50

gen_multi(ssp, device="auto", output_dir="output/")
```

The CLI writes each run to a timestamped output directory. Typical EO products include `ImageFiles/*.fits`, `Annotations/*.json`, `AnnotatedImages/*.jpg`, optional segmentation TIFFs, optional ground-truth TIFF stacks, `movie.png`, and `satsim.czml`. EO, RADAR, and passive-RF runs preserve the transformed `config.json`; analytical products are written under `AnalyticalObservations`.

## Documentation

- [Installation](docs/installation.md)
- [Usage](docs/usage.md)
- [JSON schema](schema/v1/README.md)
- [Developer setup](CONTRIBUTING.md#getting-started-for-developers)
- [Release history](HISTORY.md)
