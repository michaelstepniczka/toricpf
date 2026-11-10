"""Test tiers: the default run skips tests marked slow; `pytest --runslow` includes them
(the weekly CI job runs `pytest --runslow -m slow`).  Tests that need CYTools, PyNormaliz or
4ti2 skip themselves when the package is missing."""
import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run the tests marked slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
