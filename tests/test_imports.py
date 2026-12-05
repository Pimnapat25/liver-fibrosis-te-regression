import importlib

import pytest

MODULES = [
    "liver_te",
    "liver_te.config",
    "liver_te.data",
    "liver_te.preprocessing",
    "liver_te.metrics",
    "liver_te.model",
    "liver_te.engine",
    "liver_te.medgemma.formatting",
    "liver_te.medgemma.train",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name: str) -> None:
    importlib.import_module(name)
