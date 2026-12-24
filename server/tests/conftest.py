import pytest

from .support import make_lab


@pytest.fixture
def lab(tmp_path):
    return make_lab(tmp_path)
