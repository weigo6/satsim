Image transforms
================

This directory preserves the image transform API used by SatSim. The current
implementation uses PyTorch. The original API and tests came from TensorFlow
Addons. Historical source paths follow for attribution.

Original Git Repo:

```
git clone https://github.com/tensorflow/addons.git
```

Copy files:

```
tensorflow_addons/__init__.py
tensorflow_addons/image/__init__.py
tensorflow_addons/image/transform_ops.py
tensorflow_addons/image/translate_ops.py
tensorflow_addons/image/utils.py
tensorflow_addons/utils/__init__.py
tensorflow_addons/utils/types.py
```

Edit files:

* remove lines from `__init__.py`
* remove lines from `image/__init__.py`
* replace `import tensorflow_addons` with `import satsim.tfa`
