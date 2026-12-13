```{highlight} shell
```

# Contributing

## Getting Started for Developers

1. Start from a checkout of this PyTorch port.
2. Follow [installation](docs/installation.md) and install the test extra.

3. Create a branch for local development:

   ```
   $ git checkout -b name-of-your-bugfix-or-feature
   ```

4. When you're done making changes, check that your changes pass flake8 and the
   tests, including testing other Python versions with tox:

   ```
   $ flake8 satsim tests
   $ python -m pytest tests
   $ tox
   ```

5. Commit your changes and push your branch to GitHub:

   ```
   $ git add .
   $ git commit -m "Your detailed description of your changes."
   $ git push origin name-of-your-bugfix-or-feature
   ```

6. Submit a pull request at <https://github.com/ssc-ai/satsim/pulls>

## Merge Request Guidelines

Before you submit a merge request, check that it meets these guidelines:

1. The merge request should include tests.
2. If the merge request adds functionality, the docs should be updated. Put
   your new functionality into a function with a docstring.
3. The merge request should work for Python 3.10 through 3.12.

## Tips

Run coverage without opening a browser on a headless host:

```bash
make coverage BROWSER=true
```

`make cpucoverage BROWSER=true` hides GPUs from the test process. Both targets
use the coverage module installed for `python3`. GPU-only tests skip on CPU;
renderer tolerances can also depend on the PyTorch version and device.

The `test`, `testp`, `coverage`, and `cpucoverage` Make targets default the
OpenBLAS, OpenMP, Numba, and PyTorch thread pools to one worker each to avoid
oversubscribing the host. Existing environment values are respected; overrides
can also be passed to make, for example
`make coverage OMP_NUM_THREADS=4 BROWSER=true`. These defaults apply only
to the test and coverage Make targets.

If PyTorch aborts with a native error, disable pytest's output capture so
the diagnostic preceding the Python stack trace is retained:

```bash
set -o pipefail
PYTEST_ADDOPTS="-s -vv" make coverage BROWSER=true 2>&1 | tee coverage-native.log
```

Keep the native diagnostic and PyTorch/CUDA versions with the failure report.
The Python stack trace alone identifies the active operation, but may not
explain why the native runtime aborted.

To run a subset of tests:

```
$ py.test tests.test_satsim
```

If your environment cannot find the `satsim` CLI, try relogging into the your
shell. Alternatively, try this if on a Linux system:

```
$ export PATH=$PATH:$HOME/.local/bin
```

## Deploying

A reminder for the maintainers on how to deploy.
Confirm the intended release version in `setup.cfg`, `setup.py`,
`satsim/__init__.py`, `docs/conf.py`, the Dockerfiles and the Docker tags in
`Makefile`. Finalize the matching entry in `HISTORY.md` by removing
`(unreleased)` and documenting behavior and API changes.

If the release branch already has the intended version, do not run
`bumpversion patch`: it would advance to the following release. For a new
patch version, use `bumpversion --no-commit --no-tag patch` and update the remaining
version references listed above before review.

After reviewing and committing the release changes, run the test/coverage,
lint and documentation checks. Build the source distribution and wheel with
`make dist BROWSER=true`, then validate them with `python3 -m twine check
dist/*`. `make release` uploads packages to PyPI; use it only when ready to
publish.

Tag the reviewed release commit with its exact version (for example,
`v0.27.2`) and push the branch and that tag:

```
$ git tag v0.27.2
$ git push
$ git push origin v0.27.2
```

## Other Ways of Contributing

### Report Bugs

Report bugs at <https://github.com/ssc-ai/satsim/issues>.

If you are reporting a bug, please include:

- Your operating system name and version.
- Any details about your local setup that might be helpful in troubleshooting.
- Detailed steps to reproduce the bug.

### Write Documentation

SatSim could always use more documentation, whether as part of the
official SatSim docs, in docstrings, or even on the web in blog posts,
articles, and such. To make the html documentation, run:

```
$ make docs
```

HTML output will be in the directory, `satsim/docs/_build/html`.

### Submit Feedback

The best way to send feedback is to file an issue at <https://github.com/ssc-ai/satsim/issues>.

If you are proposing a feature:

- Explain in detail how it would work.
- Keep the scope as narrow as possible, to make it easier to implement.
