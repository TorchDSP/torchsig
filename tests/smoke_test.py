"""Smoke test for built torchsig distributions.

Executed as a plain script (not under pytest) against the installed wheel
or source distribution, not the repo checkout — see `.github/workflows/publish.yml`:

    uv run --isolated --no-project --with dist/*.whl tests/smoke_test.py
    uv run --isolated --no-project --with dist/*.tar.gz tests/smoke_test.py
"""

import torchsig

assert isinstance(torchsig.__version__, str)
assert torchsig.__version__, "torchsig.__version__ is missing"

print(f"torchsig {torchsig.__version__} imported successfully")
