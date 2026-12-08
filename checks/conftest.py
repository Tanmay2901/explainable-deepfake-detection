"""Teacher file: shared setup for the checks. You don't need to edit this."""

import sys
from pathlib import Path

import pytest

CHECKS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CHECKS_DIR))  # so checks can import make_test_clips
sys.path.insert(0, str(CHECKS_DIR.parent / "src"))  # your code, even before pip install -e


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    """Fresh practice clips in a temporary folder, made once per test run."""
    from make_test_clips import make_clips

    return make_clips(tmp_path_factory.mktemp("clips"))
