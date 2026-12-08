"""Teacher file: helper used by the checks. You don't need to edit this."""

import importlib

import pytest


def your_function(module: str, name: str, exercise: str):
    """Find one of your functions, or fail with a message that says what to create."""
    mod = None
    try:
        mod = importlib.import_module(f"deepfake_xai.{module}")
    except ModuleNotFoundError as err:
        if err.name not in ("deepfake_xai", f"deepfake_xai.{module}"):
            raise  # your file exists but imports something that isn't installed
    if mod is None:
        pytest.fail(f"Exercise {exercise}: create src/deepfake_xai/{module}.py "
                    f"(see guide/01_data_alignment.md)", pytrace=False)
    fn = getattr(mod, name, None)
    if fn is None:
        pytest.fail(f"Exercise {exercise}: add a function named {name} "
                    f"to src/deepfake_xai/{module}.py", pytrace=False)
    return fn
