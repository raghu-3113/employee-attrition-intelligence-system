import pytest

from attrition.data import load_data
from attrition.model import score


@pytest.fixture(scope="session")
def data():
    return load_data()


@pytest.fixture(scope="session")
def predictions(data):
    return score(data)
