import sys
from importlib.metadata import version

import pydantic

import flexfrag


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 10)


def test_package_version() -> None:
    assert flexfrag.__version__ == "0.1.0"
    assert version("flexfrag-simulator") == "0.1.0"


def test_pydantic_version() -> None:
    assert pydantic.__version__ == "2.9.2"
