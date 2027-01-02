import sys

import pytest


@pytest.fixture(autouse=True)
def close_simulated_boards():
    yield
    helper = sys.modules.get(f"{__package__}.simulated_stage")
    if helper is not None:
        helper.close_all()
