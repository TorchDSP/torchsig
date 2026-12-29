<a align="center" href="https://torchsig.com">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/TorchDSP/torchsig/main/docs/torchsig_logo_white_dodgerblue.png">
        <img src="https://raw.githubusercontent.com/TorchDSP/torchsig/main/docs/logo.png" width="500">
    </picture>
</a>

-----

[TorchSig](https://torchsig.com) is an open-source signal processing machine learning toolkit based on the PyTorch data handling pipeline. The user-friendly toolkit simplifies common digital signal processing operations, augmentations, and transformations when dealing with both real and complex-valued signals. TorchSig streamlines the integration process of these signals processing tools building on PyTorch, enabling faster and easier development and research for machine learning techniques applied to signals data, particularly within (but not limited to) the radio frequency domain.

# Getting Started

## Prerequisites
- Ubuntu &ge; 24.04
- Hard drive storage with &ge; 1 TB
- CPU with &ge; 4 cores
- GPU with &ge; 16 GB storage (recommended)
- Python &ge; 3.12

We highly recommend Ubuntu or using a Docker container.

## Installation
### End users (from PyPI)
```
# in a uv-managed project (recommended):
uv add torchsig

# in any environment you already have (uv):
uv pip install torchsig

# with pip:
pip install torchsig
```

### From source
Clone the `torchsig` repository and install with [uv](https://docs.astral.sh/uv/) — recommended, because it installs exactly the versions pinned in `uv.lock` and creates a project-local `.venv` (editors pick it up automatically):
```
git clone https://github.com/TorchDSP/torchsig.git
cd torchsig

# install uv if you don't have it:
curl -LsSf https://astral.sh/uv/install.sh | sh

# runtime only (for normal usage)
uv sync --locked

# full development environment (contributors): dev + notebooks extras
make install
```
Specific extras with uv (each creates/updates `./.venv` from the lockfile):
```
uv sync --locked --extra dev        # testing, linting, coverage, docs
uv sync --locked --extra notebooks  # jupyter + notebook test harness
uv sync --locked --extra examples   # example notebooks (large: ultralytics, timm, ...)
uv sync --locked --all-extras       # everything
```
No `uv`? The pip equivalents still work, but you'll resolve fresh (unlocked) versions:
```
# Runtime only (for normal usage)
pip install -e .

# Full development environment (for contributors)
pip install -e ".[dev]"

# Documentation build environment
pip install -e ".[docs]"

# To run the notebooks
pip install -e .[notebooks]

# To run the notebooks, including examples
pip install -e .[examples]
```
> **Note for Linux users:** on Linux, `torch` and `torchaudio` resolve to CPU-only wheels — much smaller downloads and no CUDA dependency, which is what CI uses. If you have a GPU on Linux, reinstall from the CUDA index after syncing, e.g. `uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124` (see [pytorch.org](https://pytorch.org) for the current CUDA index for your driver). This applies to `uv` and `pip` installs alike.

**When to use which command?**

* `uv sync --locked` (or `pip install -e .`) — pulls in only the runtime dependencies (PyTorch, OpenCV, etc.).
  Use this if you just want to run the library in your own projects.

* `make install` — installs the **dev** and **notebooks** extras from `uv.lock`.
  Use this when you plan to develop, run the test suite, or contribute code back to the project.
  Equivalent: `uv sync --locked --extra dev --extra notebooks` (or `pip install -e ".[dev]"` with pip).

* `uv sync --locked --extra dev` — testing, linting, coverage tools; also includes the documentation dependencies.
  Choose this over `make install` if you don't need the notebooks machinery.

* `uv sync --locked --extra docs` — installs the Sphinx documentation toolchain without the testing and linting tools (already included in `dev`).

* `uv sync --locked --extra notebooks` — adds the **notebooks** extra (jupyter + nbmake/pytest-split).
  Included in `make install`. Choose this when you plan to develop or run notebooks for the project.

* `uv sync --locked --extra examples` — adds the **examples** extra, including optional dependencies to run all examples in the notebooks and scripts (ultralytics, timm, scikit-learn, ...; large footprint, not in `make install`).

### Cache location

TorchSig caches generated polyphase filter weights in the current user's cache
directory. Set `TORCHSIG_CACHE_DIR` to use a different location, for example
`export TORCHSIG_CACHE_DIR=/path/to/cache` on Linux or macOS, or
`$env:TORCHSIG_CACHE_DIR = "C:\path\to\cache"` in PowerShell. When it is not
set, TorchSig uses `%LOCALAPPDATA%\torchsig` on Windows and
`$XDG_CACHE_HOME/torchsig` (or `~/.cache/torchsig`) elsewhere.

# Examples and Tutorials

TorchSig has a series of Jupyter notebooks in the `examples/` directory. View the README inside `examples/` to learn more.

# Usage

## Generating Datasets with Python
TorchSig uses a unified dataset architecture. Create datasets using the Python API:
```python
# define dataset metadata, can override defaults
dataset_metadata = TorchSigDefaults().default_dataset_metadata

# optionally, apply impairments
impairments = Impairments(level=0)
burst_impairments = impairments.signal_transforms
whole_signal_impairments = impairments.dataset_transforms

# create the dataset
dataset = TorchSigIterableDataset(
    metadata=dataset_metadata,
    transforms=[whole_signal_impairments, Spectrogram(fft_size=dataset_metadata["fft_size"])],
    component_transforms=[burst_impairments],
)
# create a dataloader (reproducible)
dataloader = WorkerSeedingDataLoader(dataset, batch_size=2)

# save the dataset to disk
dataset_creator = DatasetCreator(
    dataset_length=20,
    dataloader=dataloader,
    root="./sample_dataset",
    overwrite=True,
    multithreading=False,
)
dataset_creator.create()

# load the dataset in from disk
static_dataset = StaticTorchSigDataset(
    root="./sample_dataset",
)

print(static_dataset[0])
```

# Docker
One option for running TorchSig is within Docker. Start by building the Docker container:

```bash
docker build -t torchsig -f docker/Dockerfile .
```

And then you can launch a Docker instance:
```bash
docker run -it torchsig
```
See `docker/README.md` to learn more.

# Development
To contribute to our library, please make sure to run the following:

```bash
# full development environment (uv, from uv.lock — creates ./.venv)
make install

# pytests all pass
make test

# pylint score > 9/10
uv run pylint --rcfile=.pylintrc torchsig

# not required
# but helpful for maintaining PEP 8 Style Guide
make lint
```
All of the above need to pass in order to contribute to our Github. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full setup guide. Prefer working inside the project environment — either `source .venv/bin/activate` or prefix commands with `uv run` (e.g. `uv run pytest`).

# Key Features
TorchSig provides many useful tools to facilitate and accelerate research on signals processing machine learning technologies:
- **Unified Dataset Architecture**: TorchSig features a single, flexible dataset system that supports both signal classification (single signal) and signal detection (multiple signals) tasks through configuration.
- **Comprehensive Signal Library**: Support for 60+ signal types across all major modulation families (FSK, QAM, PSK, ASK, OFDM, Analog) with realistic impairments and channel effects.
- **Advanced Transform System**: Numerous signals processing transforms enable existing ML techniques to be employed on signals data, with unified impairment models supporting perfect, cabled, and wireless channel conditions.

## Core Classes
- **`Signal` and `SignalMetadataObject`**: Enable signal objects and metadata to be seamlessly handled and operated on throughout the TorchSig infrastructure.
- **`TorchSigIterableDataset`**: Unified dataset class that synthetically creates, augments, and transforms signals datasets. Behavior (classification vs detection) is determined by configuration parameters.
  - Can generate samples infinitely when `num_samples=None`, or finite datasets when `num_samples` is specified.
  - Dataset type determined by `num_signals_max`: 1 for classification, >1 for detection tasks.
- **`DatasetCreator`**: Writes a PyTorch `DataLoader` containing a `TorchSigIterableDataset` objects to disk with progress tracking and memory optimization.
- **`StaticTorchSigDataset`**: Loads previously generated datasets from disk back into memory.
  - Can access previously generated samples efficiently.
  - Supports both classification and detection datasets through unified interface.



# Documentation
Documentation can be found [online](https://torchsig.readthedocs.io/latest/) or built locally by following the instructions below (the `dev` extra installed by `make install` already includes the documentation toolchain).
```
make install
make docs
firefox docs/build/html/index.html
```

## Development Workflow

This project uses [uv](https://docs.astral.sh/uv/) for dependency management: `make install` installs the locked dependency set from `uv.lock` into a project-local `.venv`, and tool invocations go through `uv run`. The environment is ready immediately after `make install`; you can also activate it with `source .venv/bin/activate`. If you add or upgrade dependencies, update `pyproject.toml`, run `make lock`, and commit the updated `uv.lock` — CI installs with `uv sync --locked` and fails if the lockfile is out of date.

This provides a standardized set of shortcuts for common development tasks, ensuring consistency across different environments.

### Common Commands

| Command | Description | Tool Used |
| :--- | :--- | :--- |
| `make install` | Installs dependencies from `uv.lock` (`dev` + `notebooks` extras) into `./.venv`. | `uv sync --locked` |
| `make lock` | Re-resolves and updates `uv.lock` after dependency changes. | `uv lock` |
| `make test` | Runs the fast test suite by default, skipping tests marked `slow` and CPU-only tests marked `slow_no_gpu`. | `uv run pytest` |
| `make test TEST_MODE=full` | Runs the full test suite, including `slow` and `slow_no_gpu` tests. | `uv run pytest` |
| `make test TEST_MODE=fast` | Runs the default fast test suite explicitly. | `uv run pytest` |
| `make test-cov` | Runs tests and generates a detailed coverage report. | `uv run pytest --cov` |
| `make test-notebooks` | Executes all Jupyter notebooks to verify they run without errors. | `uv run pytest --nbmake` |
| `make test-notebooks-clean` | Removes stamp files created by notebook execution. | `shell` |
| `make clean-notebooks` | Removes all output from executed notebooks. | `nb-clean` |
| `make lint` | Performs static analysis to find bugs and style issues. | `uv run ruff` |
| `make format` | Automatically formats the codebase to project standards. | `uv run ruff` |
| `make fix` | Automatically fixes linting errors and formats the code. | `uv run ruff` |
| `make clean` | Wipes `__pycache__`, test caches, `/tmp` artifacts, and generated polyphase-weight cache files. | `shell` |
| `make build` | Builds source distribution (sdist) and wheel for PyPI. | `uv build` |
| `make verify` | Validates distribution files and lists them (pre-publish check). | `uvx twine check`, `shell` |
| `make publish` | Uploads distribution files to PyPI. | `uv publish` |
| `make docs` | Builds the HTML documentation. | `uv run sphinx` |
| `make open-docs` | Opens the built documentation in the default browser. | `shell` |
| `make benchmarks` | Runs the benchmarks. | `uv run pytest --benchmark-only` |
| `make benchmarks-clean` | Removes previous benchmark results. | `shell` |

For a full list of available targets and descriptions, run:
```bash
make help
```

Note for Windows Users: make is a Unix utility. To use these commands on Windows, please use WSL (Windows Subsystem for Linux), Git Bash, or install make via Chocolatey.

### Pre-commit Hooks

TorchSig uses `pre-commit` to run automated checks before commits. After installing the development dependencies, install the Git hooks with:

```bash
uv run pre-commit install
```

To run all pre-commit checks manually:

```bash
uv run pre-commit run --all-files
```

The hooks will automatically run on staged files when committing. If a hook modifies a file, review and stage the changes before committing again.

# License
TorchSig is released under the MIT License. The MIT license is a popular open-source software license enabling free use, redistribution, and modifications, even for commercial purposes, provided the license is included in all copies or substantial portions of the software. TorchSig has no connection to MIT, other than through the use of this license.

# Publications
| Title | Year  | Cite (APA) |
| ----- | ----  | ---------- |
| [TorchSig 2.0: Dataset Customization, New Transforms and Future Plans](https://events.gnuradio.org/event/26/contributions/752/) | 2025 | Oh, E., Mullins, J., Carrick, M., Vondal, M., Hoffman, J., Leonardo, F., Toliver, P., Miller, R. (2025, September). TorchSig 2.0: Dataset Customization, New Transforms and Future Plans. In Proceedings of the GNU Radio Conference (Vol. 10, No. 1). |
| [TorchSig: A GNU Radio Block and New Spectrogram Tools for Augmenting ML Training](https://events.gnuradio.org/event/24/contributions/628/) | 2024 | Vallance, P., Oh, E., Mullins, J., Gulati, M., Hoffman, J., & Carrick, M. (2024, September). TorchSig: A GNU Radio Block and New Spectrogram Tools for Augmenting ML Training. In Proceedings of the GNU Radio Conference (Vol. 9, No. 1). |
| [Large Scale Radio Frequency Wideband Signal Detection & Recognition](https://doi.org/10.48550/arXiv.2211.10335)| 2022 | Boegner, L., Vanhoy, G., Vallance, P., Gulati, M., Feitzinger, D., Comar, B., & Miller, R. D. (2022). Large Scale Radio Frequency Wideband Signal Detection & Recognition. arXiv preprint arXiv:2211.10335. |
| [Large Scale Radio Frequency Signal Classification](https://doi.org/10.48550/arXiv.2207.09918) | 2022 | Boegner, L., Gulati, M., Vanhoy, G., Vallance, P., Comar, B., Kokalj-Filipovic, S., ... & Miller, R. D. (2022). Large Scale Radio Frequency Signal Classification. arXiv preprint arXiv:2207.09918. |


# Citing TorchSig

Please cite TorchSig if you use it for your research or business.

```bibtext
@misc{torchsig,
  title={Large Scale Radio Frequency Signal Classification},
  author={Luke Boegner and Manbir Gulati and Garrett Vanhoy and Phillip Vallance and Bradley Comar and Silvija Kokalj-Filipovic and Craig Lennon and Robert D. Miller},
  year={2022},
  archivePrefix={arXiv},
  eprint={2207.09918},
  primaryClass={cs-LG},
  note={arXiv:2207.09918}
  url={https://arxiv.org/abs/2207.09918}
}
```
