# Install the PyTorch port

Use this checkout in an isolated Python 3.11 environment. For the tested
Windows NVIDIA configuration, run the following commands from the project root.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .\.venv\Scripts\python.exe -e '.[test]'
.\.venv\Scripts\satsim.exe run --device cuda:0 --output_dir output tests/config_static.json
```

For a CPU installation, select the CPU wheel in a fresh virtual environment.

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
satsim run --device cpu --output_dir output tests/config_static.json
```

The test extra installs pytest and jsonschema. For a simulation without test
dependencies, install the local project with `-e .`. The upstream PyPI package
uses a different backend. For SSTR7, set `SATSIM_SSTR7_PATH` to the directory
containing `sstrc.acc` before starting SatSim. See `WINDOWS_PYTORCH.md` in
the repository root for the full catalog example and benchmark commands.
