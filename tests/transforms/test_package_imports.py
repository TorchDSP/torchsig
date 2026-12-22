import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    ["base_transforms", "functional", "impairments", "metadata_transforms", "transforms"],
)
def test_transform_package_lazy_exports_resolve(module_name):
    package = importlib.import_module("torchsig.transforms")

    assert module_name in package.__all__
    module = getattr(package, module_name)
    assert module.__name__ == f"torchsig.transforms.{module_name}"
